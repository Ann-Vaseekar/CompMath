import numpy as np


def Grid2D(x: tuple, y: tuple, nx: int, ny:int):
    """
    Build a uniform 2D grid covering a rectangular domain.

    Parameters
    ----------
    x : tuple of float - (x_min, x_max), the domain limits in x.
    y : tuple of float - (y_min, y_max), the domain limits in y.
    nx : int - Number of grid points in x, including both boundaries.
    ny : int - Number of grid points in y, including both boundaries.

    Returns
    -------
    list of ndarray - [xg, yg], coordinate arrays of shape (nx, ny) using "ij" indexing.
    """

    x = np.linspace(x[0], x[1], nx)
    y = np.linspace(y[0], y[1], ny)
    return np.meshgrid(x, y, indexing="ij")


def initial_condition(xg, yg):
    """
    Evaluate the initial condition sin(pi x) sin(pi y) on the grid.

    Parameters
    ----------
    xg : ndarray - x coordinates of the grid points.
    yg : ndarray - y coordinates of the grid points, same shape as xg.

    Returns
    -------
    ndarray - Initial field, same shape as xg.
    """

    u = np.sin(np.pi * xg) * np.sin(np.pi * yg) 

    return u


def exact_solution(xg, yg, diffusivity, t, nt, save_every=None):
    """
    Evaluate the analytical solution of the 2D heat equation at discrete times.

    Valid on the unit square with zero Dirichlet boundaries and the initial
    condition sin(pi x) sin(pi y).

    Parameters
    ----------
    xg : ndarray - x coordinates of the grid points.
    yg : ndarray - y coordinates of the grid points, same shape as xg.
    diffusivity : float - Thermal diffusivity D.
    t : float - Final time.
    nt : int - Number of time steps between 0 and t.
    save_every : int, optional - Keep every save_every-th step. The initial and final states are always kept. If None, every step is kept.

    Returns
    -------
    list of ndarray - Solution frames in time order.
    """

    u0 = np.sin(np.pi * xg) * np.sin(np.pi * yg) 

    dt = t/nt
    u_frames = [u0.copy()]
    curr_t = 0

    if save_every is not None:
        for i in range(1, nt):
            curr_t += dt
            u = np.exp(-2 * diffusivity * np.pi**2 * curr_t) * u0
            if i % save_every == 0:
                u_frames.append(u.copy())
    else:
        for _ in range(1, nt):
            curr_t += dt
            u = np.exp(-2 * diffusivity * np.pi**2 * curr_t) * u0
            u_frames.append(u.copy())

    curr_t += dt
    u = np.exp(-2 * diffusivity * np.pi**2 * curr_t) * u0
    u_frames.append(u.copy())

    return u_frames


def error_calculations(u_exact, u_numeric, type="max"):
    """
    Measure the error between a reference solution and a numerical solution.

    Parameters
    ----------
    u_exact : ndarray - Reference solution.
    u_numeric : ndarray - Numerical solution, same shape as u_exact.
    type : {"max", "L2"}, optional - "max" gives the maximum absolute error. "L2" gives the relative L2 error.

    Returns
    -------
    float - The error.

    Raises
    ------
    ValueError - If type is not "max" or "L2".
    """

    error = u_exact - u_numeric

    if type == "max":
        max_error = np.max(np.abs(error))
        return max_error
    elif type == "L2":
        L2_error = (
            np.linalg.norm(error.ravel())
            / np.linalg.norm(u_exact.ravel())
        )
        return L2_error
    else:
        raise ValueError("Invalid type")