"""Intact low-temperature thermal replay of the exported native physical mesh.

This is a linear reference/fast calibration path, not runaway chemistry or gas
transport. C and G come from CUDA's cylindrical/steel mesh, including finite
contents contact and steel boundary half-resistance. Qualify against CUDA
before using any fitted parameter. All temperatures are kelvin.
"""
import numpy as np
from scipy.linalg import eigh


def _phi(x, order):
    """Entire phi_n(x), stable also for zero eigenvalues (adiabatic case)."""
    out = np.empty_like(x)
    small = abs(x) < .1
    import math
    term = np.full(np.count_nonzero(small), 1 / math.factorial(order))
    total = term.copy()
    for k in range(1, 16):
        term *= x[small] / (order + k)
        total += term
    out[small] = total
    large = x[~small]
    value = np.expm1(large) / large
    for k in range(1, order):
        value = (value - 1 / math.factorial(k)) / large
    out[~small] = value
    return out


class ThermalNetwork:
    def __init__(self, exported, bath_scale=1., contact_scale=1.):
        if bath_scale <= 0 or contact_scale <= 0:
            raise ValueError('Positive bath/contact coefficient required')
        if exported.get('max_final_relative_conductance_change', 1.) > 1e-10:
            raise ValueError('Nonlinear conductances cannot use an intact linear replay')
        self.objects = np.array([v['object'] for v in exported['volumes']])
        self.names = [v['id'] for v in exported['objects']]
        self.capacity = np.array([v['capacity_j_per_k'] for v in exported['volumes']])
        self.root_c = np.sqrt(self.capacity)
        n = len(self.capacity)
        laplacian = np.zeros((n, n))
        boundary = np.zeros(n)
        self.effective_links = []
        core_id = self.names.index('HG2')
        for edge in exported['links']:
            a, b, g = edge['a'], edge['b'], edge['g_w_per_k']
            if b < 0 and g > 0:
                series = edge['series_resistance_k_per_w']
                g = 1 / (series + (1 / g - series) / bath_scale)
            elif b >= 0 and g > 0 and ((self.objects[a] == core_id) != (self.objects[b] == core_id)):
                # Change ONLY the contact resistance; retain the native bulk
                # half-cell/steel series resistance on both sides of the face.
                series = edge['series_resistance_k_per_w']
                g = 1 / (series + (1 / g - series) / contact_scale)
            self.effective_links.append(dict(edge, g_w_per_k=g))
            laplacian[a, a] += g
            if b < 0:
                boundary[a] += g
            else:
                laplacian[b, b] += g
                laplacian[a, b] -= g
                laplacian[b, a] -= g
        self.rates, self.vectors = eigh(laplacian / self.root_c[:, None] / self.root_c[None, :])
        if self.rates[0] < -1e-9:
            raise ValueError('Thermal operator produces energy')
        self.rates = np.maximum(self.rates, 0.)
        self.bath_source = self.vectors.T @ (boundary / self.root_c)
        self.boundary_conductance = boundary
        core = self.objects == self.names.index('HG2')
        distribution = np.where(core, self.capacity, 0.)
        distribution /= distribution.sum()
        # Uniform axial conductivity gives uniform heat per physical volume.
        # Temperature-dependent R / nonuniform aging require the native solver.
        self.joule_source = self.vectors.T @ (distribution / self.root_c)

    def replay(self, times, current, bath, resistance, initial_k):
        times, current, bath = map(np.asarray, (times, current, bath))
        if not (len(times) == len(current) == len(bath)) or np.any(np.diff(times) <= 0):
            raise ValueError('Synchronized, strictly increasing input knots required')
        if resistance <= 0 or not all(np.isfinite(x).all() for x in (times, current, bath)):
            raise ValueError('Nonfinite input or invalid resistance')
        state = self.vectors.T @ (np.broadcast_to(initial_k, self.capacity.shape) * self.root_c)
        result = [self.vectors @ state / self.root_c]
        for i, dt in enumerate(np.diff(times)):
            di = (current[i+1] - current[i]) / dt
            db = (bath[i+1] - bath[i]) / dt
            x = -self.rates * dt
            p0 = self.joule_source * resistance * current[i]**2 + self.bath_source * bath[i]
            p1 = self.joule_source * resistance * 2 * current[i] * di + self.bath_source * db
            p2 = self.joule_source * resistance * di**2
            state = np.exp(x)*state + dt*_phi(x, 1)*p0 + dt**2*_phi(x, 2)*p1 + 2*dt**3*_phi(x, 3)*p2
            result.append(self.vectors @ state / self.root_c)
        return np.array(result)

    def face(self, temperatures, name):
        mask = self.objects == self.names.index(name)
        # Constant plate thickness/rho/cp makes capacity weights area weights.
        return temperatures[:, mask] @ self.capacity[mask] / self.capacity[mask].sum()

    def replay_power(self, times, power_w, bath, initial_k, *, with_ledger=False, projected=False):
        """Exact linear-source replay for an explicitly accounted heat history.

        This does not manufacture a current from heat or change charge throughput.
        The caller owns the electrical/reversible source budget. Signed power is
        allowed for reversible heat; dissipative power must be checked separately.
        """
        from scipy.signal import lfilter
        times, power, bath = map(np.asarray, (times, power_w, bath))
        if times.ndim != 1 or power.shape != times.shape or bath.shape != times.shape:
            raise ValueError('One synchronized heat and bath knot per time required')
        dt = np.diff(times)
        if len(dt) == 0 or np.any(dt <= 0) or not all(np.isfinite(x).all() for x in (times, power, bath)):
            raise ValueError('Finite, strictly increasing input required')
        initial = self.vectors.T @ (np.broadcast_to(initial_k, self.capacity.shape) * self.root_c)
        if np.max(abs(dt-dt[0])) < 1e-8:
            step = dt[0]
            x = -self.rates*step
            a, b = step*(_phi(x, 1)-_phi(x, 2)), step*_phi(x, 2)
            source = power[:, None]*self.joule_source + bath[:, None]*self.bath_source
            drive = a*source[:-1]+b*source[1:]
            modal = np.empty((len(times), len(self.rates)))
            modal[0] = initial
            decay = np.exp(x)
            for j in range(len(self.rates)):
                modal[1:, j], _ = lfilter([1.], [1., -decay[j]], drive[:, j], zi=[decay[j]*initial[j]])
        else:
            modal = [initial]
            for i, step in enumerate(dt):
                x = -self.rates*step
                left = power[i]*self.joule_source+bath[i]*self.bath_source
                right = power[i+1]*self.joule_source+bath[i+1]*self.bath_source
                modal.append(np.exp(x)*modal[-1]+step*(_phi(x, 1)*left+_phi(x, 2)*(right-left)))
            modal = np.asarray(modal)
        if projected:
            # Lifetime calibration needs three observations and the endpoint,
            # not a million full 160-node frames. Preserve the same modal state.
            temperatures = {}
            for key, name in (('core_k','HG2'), ('side_k','HG2:case:+x'), ('bottom_k','HG2:case:-z')):
                if name not in self.names:
                    continue
                mask = self.objects == self.names.index(name)
                weights = np.where(mask, self.root_c/self.capacity[mask].sum(), 0.)
                temperatures[key] = modal @ (self.vectors.T @ weights)
            if 'side_k' in temperatures and 'bottom_k' in temperatures:
                side, bottom = temperatures['side_k'], temperatures['bottom_k']
                temperatures['sensor_k'] = np.where(abs(side-bottom)>3., np.maximum(side,bottom), (side+bottom)/2)
            temperatures['final_temperature_k'] = (self.vectors @ modal[-1])/self.root_c
        else:
            temperatures = (modal @ self.vectors.T)/self.root_c
        if not with_ledger:
            return temperatures
        # Independently integrate boundary flux using exact modal integrals;
        # do not define the boundary ledger as the energy closure remainder.
        source = power[:, None]*self.joule_source + bath[:, None]*self.bath_source
        x = -dt[:, None]*self.rates
        integral_modal = (dt[:, None]*_phi(x, 1)*modal[:-1] +
                          dt[:, None]**2*(_phi(x, 2)*source[:-1] +
                                         _phi(x, 3)*(source[1:]-source[:-1])))
        boundary_out = integral_modal @ self.bath_source - (
            dt*(bath[:-1]+bath[1:])/2*self.boundary_conductance.sum())
        heat_in = dt*(power[:-1]+power[1:])/2
        stored = (modal-modal[0]) @ (self.vectors.T @ self.root_c)
        q = np.r_[0., np.cumsum(heat_in)]
        boundary = np.r_[0., np.cumsum(boundary_out)]
        return temperatures, dict(source_heat_j=q, boundary_out_j=boundary,
                                  stored_change_j=stored, residual_j=stored-q+boundary)

    def sensor(self, temperatures):
        side = self.face(temperatures, 'HG2:case:+x')
        bottom = self.face(temperatures, 'HG2:case:-z')
        return np.where(abs(side-bottom) > 3., np.maximum(side,bottom), (side+bottom)/2)
