import numpy as np
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
from IPython.display import HTML, display
import tqdm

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


def show_animation(u_frames, saved_times):
    """
    Animate the solution frames, save them to diffusion.gif and display them
    inline in a notebook.

    Parameters
    ----------
    u_frames : list of ndarray - Solution frames, as returned by FTCS.
    saved_times : list of float - Time of each frame, as returned by FTCS.

    Returns
    -------
    None
    """

    fig, ax = plt.subplots()

    im = ax.imshow(
        u_frames[0],
        cmap="bwr",
        animated=True
    )

    def ftcs(frame):
        """
        Draw a single animation frame.

        Parameters
        ----------
        frame : int - Index into u_frames and saved_times.

        Returns
        -------
        list - Updated artists, as required for blitting.
        """
        im.set_array(u_frames[frame])
        ax.set_title(f"Time = {saved_times[frame]:.4f}")
        return [im]
    
    anim = FuncAnimation(fig = fig, func = ftcs, frames = len(u_frames), interval = 50, blit = True)

    anim.save("diffusion.gif", writer="pillow", fps=20)

    plt.close(fig)
    display(HTML(anim.to_jshtml()))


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


def convergence(diffusivity, x, y, t, nt, n, conv_type="xy", error_type="max", save_every=None):
    """
    Run a convergence study, print error coefficients and plot error on log-log
    axes. Assumes the unit square.

    Parameters
    ----------
    diffusivity : float - Thermal diffusivity D.
    x : tuple of float - (x_min, x_max), the domain limits in x.
    y : tuple of float - (y_min, y_max), the domain limits in y.
    t : float - Final time.
    nt : int or list of int - Number of time steps. An int if conv_type="xy", a list if conv_type="t".
    n : int or list of int - Grid points per direction. A list if conv_type="xy", an int if conv_type="t".
    conv_type : {"xy", "t"}, optional - "xy" refines the grid and compares with the PDE solution. "t" refines the time step and compares with the semi-discrete solution, which isolates the temporal error.
    error_type : {"max", "L2"}, optional - Error norm, see error_calculations.
    save_every : int, optional - Passed to FTCS in the "xy" study. The "t" study keeps only the initial and final frames.

    Returns
    -------
    None

    Raises
    ------
    ValueError - If conv_type is not "xy" or "t".
    """

    if conv_type not in ("xy", "t"):
        raise ValueError(f"conv_type must be 'xy' or 't', got {conv_type!r}")

    scalar_name, scalar, seq_name, seq = (
        ("nt", nt, "n", n) if conv_type == "xy" else ("n", n, "nt", nt)
    )

    if not isinstance(scalar, (int, np.integer)):
        raise TypeError(f"{scalar_name} must be an int when conv_type={conv_type!r}")

    if not isinstance(seq, (list, tuple, np.ndarray)):
        raise TypeError(f"{seq_name} must be a sequence when conv_type={conv_type!r}")

    if conv_type=="xy":
        error = np.zeros(len(n))

        for i in tqdm.tqdm(range(len(n))):
            xg, yg = Grid2D(x, y, n[i], n[i])
            dx = (x[1] - x[0])/(n[i]-1)
            u = initial_condition(xg, yg)
            u_exact = exact_solution(xg, yg, diffusivity, t, nt, save_every=nt)
            u_numeric, _ = FTCS(u, x, y, n[i], n[i], diffusivity, t, nt, save_every=save_every)
            error[i] = error_calculations(u_exact[-1], u_numeric[-1], type=error_type)
            print(f"Coefficient for h={dx}: {error[i]/dx**2}")

    else:
        error = np.zeros(len(nt))

        for i in tqdm.tqdm(range(len(nt))):
            xg, yg = Grid2D(x, y, n, n)
            dt = t/nt[i]
            u = initial_condition(xg, yg)
            h = (x[1] - x[0]) / (n - 1)
            lam_h = 8 * diffusivity * np.sin(np.pi * h / 2)**2 / h**2   # assumes unit square
            u_ref = np.exp(-lam_h * t) * u.copy()
            u_numeric, _ = FTCS(u, x, y, n, n, diffusivity, t, nt[i], save_every=nt[i])
            error[i] = error_calculations(u_ref, u_numeric[-1], type=error_type)
            print("Coefficient:", dt, error[i]/dt)


    if conv_type == "xy":
        step = (x[1] - x[0]) / (np.asarray(n) - 1)
        order = 2
        symbol, xlabel = "h", r"Grid spacing $h$"
        title = f"Spatial convergence (nt = {nt})"
    else:
        step = t / np.asarray(nt)
        order = 1
        symbol, xlabel = r"\Delta t", r"Time step $\Delta t$"
        title = f"Temporal convergence (n = {n})"

    slope = np.polyfit(np.log(step), np.log(error), 1)[0]
    reference = error[0] * (step / step[0])**order
    ylabel = "Max absolute error" if error_type == "max" else r"Relative $L_2$ error"

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(step, error, "o-", label=f"FTCS (fitted slope {slope:.2f})")
    ax.loglog(step, reference, "k--", label=rf"$O({symbol}^{order})$ reference")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n$D$ = {diffusivity}, $t$ = {t}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    plt.show()
