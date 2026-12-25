"""Device L-BFGS for the unconstrained, signed potential-correction fields.

Use the compact form of the two-loop recursion so that a search direction
needs a few matrix-vector products, independent of the history length.
The line search and the outer iteration stay inside the same compiled call.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class _History(NamedTuple):
    steps: jax.Array
    changes: jax.Array
    inverse: jax.Array
    scale: jax.Array

    def recent(self, limit):
        # A trailing principal block of the inverse of a triangular matrix
        # is the inverse of its trailing principal block.
        return _History(
            self.steps[-limit:],
            self.changes[-limit:],
            self.inverse[-limit:, -limit:],
            self.scale,
        )


def _empty_history(x, size):
    rows = jnp.zeros((size, x.size), dtype=x.dtype)
    return _History(rows, rows, jnp.eye(size, dtype=x.dtype), jnp.ones((), x.dtype))


def _append(history, step, change):
    # Normalize each (s,y) by sqrt(s.T y). R = triu(S Y.T) then has
    # unit diagonal. Unused pairs are zero with a unit diagonal in R.
    steps, changes, inverse, _ = history
    curvature = step @ change
    scale = curvature / (change @ change)
    step = step / jnp.sqrt(curvature)
    change = change / jnp.sqrt(curvature)
    # Removing the oldest pair from an upper triangular matrix just drops
    # the first row and column of its inverse. Append by block inversion.
    retained = inverse[1:, 1:]
    column = -retained @ (steps[1:] @ change)
    top = jnp.concatenate((retained, column[:, None]), axis=1)
    return _History(
        jnp.concatenate((steps[1:], step[None])),
        jnp.concatenate((changes[1:], change[None])),
        jnp.concatenate((top, inverse[-1:])),
        scale,
    )


def _direction(history, gradient):
    steps, changes, inverse, scale = history
    alpha = inverse @ (steps @ gradient)
    residual = scale * (gradient - changes.T @ alpha)
    correction = inverse.T @ (alpha - changes @ residual)
    return -residual - steps.T @ correction


class _Point(NamedTuple):
    x: jax.Array
    value: jax.Array
    gradient: jax.Array


class _Trial(NamedTuple):
    calls: jax.Array
    point: _Point
    accepted: jax.Array
    at_tolerance: jax.Array


class _Sample(NamedTuple):
    step: jax.Array
    value: jax.Array
    slope: jax.Array

    def shifted(self, rate):
        return _Sample(self.step, self.value - self.step * rate, self.slope - rate)


class _Search(NamedTuple):
    step: jax.Array
    best: _Sample
    other: _Sample
    bracketed: jax.Array
    width: jax.Array
    previous_width: jax.Array
    lower: jax.Array
    upper: jax.Array
    stage_one: jax.Array
    trial: _Trial


def _cubic_fraction(left, right):
    """Minimizer of the endpoint Hermite cubic as a fraction of the interval."""
    interval = right.step - left.step
    theta = left.slope + right.slope - 3 * (right.value - left.value) / interval
    root = jnp.sqrt(jnp.maximum(0.0, theta**2 - left.slope * right.slope))
    root = jnp.copysign(root, interval)
    return (root + theta - left.slope) / (2 * root + right.slope - left.slope)


def _interpolate(state, best, other, sample):
    """More–Thuente interval update, using the shifted loss during stage one."""
    t = sample.step
    delta = t - best.step
    increased = sample.value > best.value
    crossed = jnp.sign(sample.slope) * jnp.sign(best.slope) < 0
    falling = jnp.abs(sample.slope) < jnp.abs(best.slope)

    # An increase brackets a minimum. Safeguard the cubic with a quadratic
    # through both values and the derivative at the better endpoint.
    cubic = _cubic_fraction(best, sample)
    secant = (sample.value - best.value) / delta
    quadratic = -0.5 * best.slope / (secant - best.slope)
    shorter = jnp.abs(cubic) < jnp.abs(quadratic)
    high = best.step + delta * jnp.where(shorter, cubic, 0.5 * (cubic + quadratic))

    # When the slope changes sign, select the longer of the secant and
    # cubic steps from the current sample back towards the bracket.
    ratio = _cubic_fraction(sample, best)
    minimum = t - ratio * delta
    linear = t - sample.slope * delta / (sample.slope - best.slope)
    sign_change = jnp.where(jnp.abs(minimum - t) > jnp.abs(linear - t), minimum, linear)

    # Otherwise extrapolate until bracketed, then limit the step to the
    # interior of the bracket. A growing slope uses the opposite endpoint.
    bound = jnp.where(delta > 0, state.upper, state.lower)
    extrapolate = jnp.where((ratio < 0) & jnp.isfinite(ratio), minimum, bound)
    nearer = jnp.abs(extrapolate - t) < jnp.abs(linear - t)
    near = jnp.where(nearer, extrapolate, linear)
    far = jnp.where(nearer, linear, extrapolate)
    limit = t + 0.66 * (other.step - t)
    near = jnp.where(delta > 0, jnp.minimum(near, limit), jnp.maximum(near, limit))
    reduced = jnp.where(state.bracketed, near, jnp.clip(far, state.lower, state.upper))
    opposite = t + _cubic_fraction(sample, other) * (other.step - t)
    growing = jnp.where(state.bracketed, opposite, bound)
    step = jnp.where(falling, reduced, growing)
    step = jnp.where(increased, high, jnp.where(crossed, sign_change, step))
    return step, increased, crossed


def _line_search(evaluate, start, direction, first_step, budget, ftol):
    """Search for a strong Wolfe step at the original L-BFGS-B tolerances."""
    slope = start.gradient @ direction
    initial = jnp.where(first_step, 1 / jnp.linalg.norm(direction), 1.0)
    tolerance = ftol * jnp.maximum(1.0, jnp.abs(start.value))
    rate = 1e-3 * slope
    maximum = 1e10
    origin = _Sample(0.0, start.value, slope)

    def iteration(state):
        t = state.step
        point = evaluate(start.x + t * direction)
        derivative = point.gradient @ direction
        finite = jnp.isfinite(point.value) & jnp.isfinite(derivative)
        decrease = finite & (point.value <= start.value + t * rate)
        curvature = jnp.abs(derivative) <= -0.9 * slope
        # At roundoff keep the previous point only if the predicted change
        # of the full step and the measured change are both within ftol.
        tiny = (
            finite
            & curvature
            & (-slope * jnp.maximum(t, initial) <= tolerance)
            & (jnp.abs(point.value - start.value) <= tolerance)
        )
        trial = _Trial(state.trial.calls + 1, point, decrease & curvature, tiny)
        sample = _Sample(t, jnp.where(finite, point.value, jnp.inf), derivative)
        stage_one = state.stage_one & ~(decrease & (derivative >= 0))
        shift = jnp.where(
            stage_one & (sample.value <= state.best.value) & ~decrease, rate, 0.0
        )
        step, high, crossed = _interpolate(
            state,
            state.best.shifted(shift),
            state.other.shifted(shift),
            sample.shifted(shift),
        )

        def select(flag, a, b):
            return jax.tree_util.tree_map(lambda x, y: jnp.where(flag, x, y), a, b)

        other = select(high, sample, select(crossed, state.best, state.other))
        best = select(high, state.best, sample)
        bracketed = state.bracketed | high | crossed
        width = jnp.abs(best.step - other.step)
        midpoint = 0.5 * (best.step + other.step)
        # Bisect if interpolation fails to reduce the uncertainty interval.
        step = jnp.where(
            bracketed & (width >= 0.66 * state.previous_width), midpoint, step
        )
        step = jnp.where(
            jnp.isfinite(step), step, jnp.where(bracketed, midpoint, state.upper)
        )
        delta = step - best.step
        low = jnp.where(
            bracketed, jnp.minimum(best.step, other.step), step + 1.1 * delta
        )
        high = jnp.where(
            bracketed, jnp.maximum(best.step, other.step), step + 4 * delta
        )
        outside = bracketed & ((step <= low) | (step >= high))
        return _Search(
            jnp.where(outside, midpoint, jnp.clip(step, 0.0, maximum)),
            best,
            other,
            bracketed,
            jnp.where(bracketed, width, state.width),
            jnp.where(bracketed, state.width, state.previous_width),
            low,
            high,
            stage_one,
            trial,
        )

    def searching(state):
        result = state.trial
        return ~(result.accepted | result.at_tolerance) & (result.calls < budget)

    empty = _Trial(0, start, False, False)
    state = _Search(
        initial,
        origin,
        origin,
        False,
        maximum,
        2 * maximum,
        0.0,
        5 * initial,
        True,
        empty,
    )
    return jax.lax.while_loop(searching, iteration, state).trial


_RUNNING = -1
_RETRY = -2
_MESSAGES = (
    "Converged by gradient or relative objective tolerance",
    "Iteration limit reached",
    "Strong Wolfe line search failed",
    "Non-finite initial objective or gradient",
    "Function evaluation limit reached",
)


class _State(NamedTuple):
    iterations: jax.Array
    calls: jax.Array
    point: _Point
    history: _History
    status: jax.Array
    full_history: jax.Array


def minimize(
    value_and_grad,
    x,
    *,
    maxiter,
    maxfun,
    maxcor,
    maxls,
    ftol,
    gtol,
    initial_maxcor=None,
    history_growth_threshold=0.0
):
    """Start with empty history. Return the last accepted point even on failure."""

    def evaluate(x):
        value, gradient = value_and_grad(x)
        return _Point(x, value.astype(x.dtype), gradient.astype(x.dtype))

    def stationary(point):
        return jnp.max(jnp.abs(point.gradient)) <= gtol

    def iteration(state):
        k, calls, start, history, status, full = state
        if initial_maxcor is None:
            direction = _direction(history, start.gradient)
        else:
            # Start with the reference history length while finding a basin.
            # In white coordinates half the squared gradient norm is the
            # decrease predicted by the fixed reference GN model. Once small,
            # use more secant pairs to accelerate the final local iterations.
            # This only chooses a direction. Neither stopping test changes.
            predicted = 0.5 * (start.gradient @ start.gradient)
            relative = predicted / jnp.maximum(1.0, jnp.abs(start.value))
            full = full | (relative < history_growth_threshold)
            direction = jax.lax.cond(
                full,
                lambda: _direction(history, start.gradient),
                lambda: _direction(history.recent(initial_maxcor), start.gradient),
            )
        slope = direction @ start.gradient
        # A loss of positive curvature must never permit an uphill step.
        reset = (status == _RETRY) | ~jnp.isfinite(slope) | (slope >= 0)
        direction = jnp.where(reset, -start.gradient, direction)
        history = jax.lax.cond(
            reset, lambda: _empty_history(x, maxcor), lambda: history
        )
        result = _line_search(
            evaluate, start, direction, k == 0, jnp.minimum(maxls, maxfun - calls), ftol
        )
        calls += result.calls
        point = jax.lax.cond(result.accepted, lambda: result.point, lambda: start)
        k += result.accepted.astype(jnp.int32)
        step = point.x - start.x
        change = point.gradient - start.gradient
        threshold = jnp.finfo(x.dtype).eps * (-start.gradient @ step)
        history = jax.lax.cond(
            (step @ change) > threshold,
            lambda: _append(history, step, change),
            lambda: history,
        )
        scale = jnp.maximum(
            1.0, jnp.maximum(jnp.abs(start.value), jnp.abs(point.value))
        )
        converged = stationary(point) | (start.value - point.value <= ftol * scale)
        status = jnp.where(converged, 0, _RUNNING)
        # As in L-BFGS-B, discard an unhelpful quasi-Newton direction
        # and retry once from the same point with empty history. Both
        # searches must satisfy Wolfe and count towards the same budget.
        failure = jnp.where((k > 0) & ~reset, _RETRY, 2)
        status = jnp.where(~(result.accepted | result.at_tolerance), failure, status)
        status = jnp.where((status < 0) & (k >= maxiter), 1, status)
        status = jnp.where((status != 0) & (calls >= maxfun), 4, status)
        return _State(k, calls, point, history, status, full)

    point = evaluate(x)
    finite = jnp.isfinite(point.value) & jnp.all(jnp.isfinite(point.gradient))
    status = jnp.where(finite, jnp.where(stationary(point), 0, _RUNNING), 3)
    initial = _State(
        jnp.int32(0), jnp.int32(1), point, _empty_history(x, maxcor), status, False
    )
    final = jax.lax.while_loop(lambda s: s.status < 0, iteration, initial)
    return final.point, final.iterations, final.calls, final.status
