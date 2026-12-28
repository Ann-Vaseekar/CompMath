import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def FTCS(u: np.array, x, y, nx, ny, diffusivity, t, nt, save_every=None):
    """
    Solve the 2D heat equation with the FTCS scheme (forward Euler in time,
    central differences in space). Boundary values are held at their initial
    values.

    Parameters
    ----------
    u : ndarray - Initial condition, shape (nx, ny). Note: overwritten during time stepping, so pass a copy if you need it afterwards.
    x : tuple of float - (x_min, x_max), the domain limits in x.
    y : tuple of float - (y_min, y_max), the domain limits in y.
    nx : int - Number of grid points in x.
    ny : int - Number of grid points in y.
    diffusivity : float - Thermal diffusivity D.
    t : float - Final time.
    nt : int - Number of time steps between 0 and t.
    save_every : int, optional - Keep every save_every-th step. The initial and final states are always kept. If None, every step is kept.

    Returns
    -------
    u_frames : list of ndarray - Solution frames in time order.
    saved_times : list of float - Time of each frame in u_frames.

    Raises
    ------
    ValueError - If rx + ry > 0.5, where rx = D dt / dx^2 and ry = D dt / dy^2.
    """

    dt = t/nt
    dx, dy = (x[1] - x[0])/(nx-1), (y[1] - y[0])/(ny-1)
    rx, ry = diffusivity * dt / dx**2, diffusivity * dt / dy**2

    if rx + ry > 0.5:
        # Courant–Friedrichs–Lewy (CFL) stability check
        raise ValueError("failed stability check")


    u_updated = u.copy()

    def one_step_ftcs(u_updated, u):
        """
        Advance the interior points by one time step.

        Parameters
        ----------
        u_updated : ndarray - Buffer that receives the new state.
        u : ndarray - Current state.

        Returns
        -------
        tuple of ndarray - (old state, new state). The caller reuses the old array as the next output buffer.
        """

        u_updated[1:nx-1, 1:ny-1] = u[1:nx-1, 1:ny-1] + rx * (
                                u[2:nx, 1:ny-1]  + u[0:nx-2, 1:ny-1]
                                - 2 * u[1:nx-1, 1:ny-1]
                            ) + ry * (
                                u[1:nx-1, 2:ny]  + u[1:nx-1, 0:ny-2]
                                - 2 * u[1:nx-1, 1:ny-1]
                            )

        return u, u_updated

    u_frames = [u.copy()]
    saved_times = [0]

    if save_every is not None:
        for i in range(1, nt):
            u_updated, u = one_step_ftcs(u_updated, u)
            if i % save_every == 0:
                u_frames.append(u.copy())
                saved_times.append(i * dt)
    else:
        for i in range(1, nt):
            u_updated, u = one_step_ftcs(u_updated, u)
            u_frames.append(u.copy())
            saved_times.append(i * dt)

    # explicitly saving final timestep
    u_updated, u = one_step_ftcs(u_updated, u)
    u_frames.append(u.copy())
    saved_times.append(t)

    return u_frames, saved_times


def backward_euler(u, x, y, nx, ny, diffusivity, t, nt, save_every=None):
    """
    Solve the 2D heat equation with backward Euler in time and central
    differences in space. Boundary values are held at their initial values.

    Parameters
    ----------
    u : ndarray - Initial condition on the full grid, shape (nx, ny).
    x : tuple of float - (x_min, x_max), the domain limits in x.
    y : tuple of float - (y_min, y_max), the domain limits in y.
    nx : int - Number of grid points in x, including both boundaries.
    ny : int - Number of grid points in y, including both boundaries.
    diffusivity : float - Thermal diffusivity D.
    t : float - Final time.
    nt : int - Number of time steps between 0 and t.
    save_every : int, optional - Keep every save_every-th step. The initial and final states are always kept. If None, every step is kept.

    Returns
    -------
    u_frames : list of ndarray - Solution frames in time order, shape (nx, ny).
    saved_times : list of float - Time of each frame in u_frames.
    """
    dt = t / nt
    dx, dy = (x[1] - x[0]) / (nx - 1), (y[1] - y[0]) / (ny - 1)
    mx, my = nx - 2, ny - 2                      # interior unknowns

    def lap1d(n, h):
        return sp.diags([1, -2, 1], [-1, 0, 1], shape=(n, n), format="csc", dtype="float64") / h**2

    A = diffusivity * (sp.kron(lap1d(mx, dx), sp.identity(my))
                       + sp.kron(sp.identity(mx), lap1d(my, dy)))
    lu = splu((sp.identity(mx * my, format="csc") - dt * A).tocsc())

    full = u.astype(float).copy()
    b = np.zeros((mx, my))                       # boundary contributions, constant in time
    b[0, :]  += diffusivity / dx**2 * full[0, 1:-1]
    b[-1, :] += diffusivity / dx**2 * full[-1, 1:-1]
    b[:, 0]  += diffusivity / dy**2 * full[1:-1, 0]
    b[:, -1] += diffusivity / dy**2 * full[1:-1, -1]
    b = b.ravel()

    v = full[1:-1, 1:-1].ravel()
    save_every = 1 if save_every is None else save_every
    frames, times = [full.copy()], [0.0]

    for i in range(1, nt + 1):
        v = lu.solve(v + dt * b)
        if i % save_every == 0 or i == nt:
            full[1:-1, 1:-1] = v.reshape(mx, my)
            frames.append(full.copy())
            times.append(i * dt)

    return frames, times


def crank_nicolson(u, x, y, nx, ny, diffusivity, t, nt, save_every=None):
    """
    Solve the 2D heat equation with crank-nicolson in time and central
    differences in space. Boundary values are held at their initial values.

    Parameters
    ----------
    u : ndarray - Initial condition on the full grid, shape (nx, ny).
    x : tuple of float - (x_min, x_max), the domain limits in x.
    y : tuple of float - (y_min, y_max), the domain limits in y.
    nx : int - Number of grid points in x, including both boundaries.
    ny : int - Number of grid points in y, including both boundaries.
    diffusivity : float - Thermal diffusivity D.
    t : float - Final time.
    nt : int - Number of time steps between 0 and t.
    save_every : int, optional - Keep every save_every-th step. The initial and final states are always kept. If None, every step is kept.

    Returns
    -------
    u_frames : list of ndarray - Solution frames in time order, shape (nx, ny).
    saved_times : list of float - Time of each frame in u_frames.
    """
    dt = t / nt
    dx, dy = (x[1] - x[0]) / (nx - 1), (y[1] - y[0]) / (ny - 1)
    mx, my = nx - 2, ny - 2                      # interior unknowns

    def lap1d(n, h):
        return sp.diags([1, -2, 1], [-1, 0, 1], shape=(n, n), format="csc", dtype="float64") / h**2

    A = diffusivity * (sp.kron(lap1d(mx, dx), sp.identity(my))
                       + sp.kron(sp.identity(mx), lap1d(my, dy)))
    I = sp.identity(mx * my, format="csc")
    M = splu((I - dt * A * 0.5).tocsc())
    N = I + dt * A * 0.5

    full = u.astype(float).copy()
    b = np.zeros((mx, my))                       # boundary contributions, constant in time
    b[0, :]  += diffusivity / dx**2 * full[0, 1:-1]
    b[-1, :] += diffusivity / dx**2 * full[-1, 1:-1]
    b[:, 0]  += diffusivity / dy**2 * full[1:-1, 0]
    b[:, -1] += diffusivity / dy**2 * full[1:-1, -1]
    b = b.ravel()

    v = full[1:-1, 1:-1].ravel()
    save_every = 1 if save_every is None else save_every
    frames, times = [full.copy()], [0.0]

    for i in range(1, nt + 1):
        rhs = N @ v + dt * b
        v = M.solve(rhs)
        if i % save_every == 0 or i == nt:
            full[1:-1, 1:-1] = v.reshape(mx, my)
            frames.append(full.copy())
            times.append(i * dt)

    return frames, times