import numpy as np
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
from IPython.display import HTML, display
from problem import Grid2D, initial_condition, exact_solution, error_calculations
import tqdm


def show_animation(u_frames, saved_times):
    """
    Animate the solution frames, save them to diffusion.gif and display them
    inline in a notebook.

    Parameters
    ----------
    u_frames : list of ndarray - Solution frames, as returned by FTCS/backward_euler.
    saved_times : list of float - Time of each frame, as returned by FTCS/backward_euler.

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

    def draw_frame(frame):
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
    
    anim = FuncAnimation(fig = fig, func = draw_frame, frames = len(u_frames), interval = 50, blit = True)

    anim.save("diffusion.gif", writer="pillow", fps=20)

    plt.close(fig)
    display(HTML(anim.to_jshtml()))


def convergence(diffusivity, x, y, t, n, solver, nt=None, nt_scale=None,
                conv_type="xy", error_type="max"):
    """
    Run a convergence study, print error coefficients and plot error on log-log
    axes. Assumes the unit square.

    Parameters
    ----------
    diffusivity : float - Thermal diffusivity D.
    x : tuple of float - (x_min, x_max), the domain limits in x.
    y : tuple of float - (y_min, y_max), the domain limits in y.
    t : float - Final time.
    n : list of int or int - Grid points per direction, including both boundaries. A list if conv_type="xy", an int if conv_type="t".
    solver : callable - Time stepping scheme, e.g. ftcs or backward_euler. Called as solver(u, x, y, nx, ny, diffusivity, t, nt, save_every) and must return (frames, times).
    nt : list of int, optional - Number of time steps for each run. Required if conv_type="t", unused otherwise.
    nt_scale : float, optional - Required if conv_type="xy". Each grid uses nt = ceil(nt_scale * n**2) steps, so that dt scales with h^2 and the time error does not dominate the spatial error as the grid is refined.
    conv_type : {"xy", "t"}, optional - "xy" refines the grid and compares with the PDE solution. "t" refines the time step and compares with the semi-discrete solution, which isolates the temporal error.
    error_type : {"max", "L2"}, optional - Error norm, see error_calculations.

    Returns
    -------
    step : ndarray - Grid spacing h ("xy") or time step dt ("t") of each run.
    error : ndarray - Error of each run.
    nt_used : ndarray of int - Number of time steps used in each run.

    Raises
    ------
    ValueError - If conv_type is not "xy" or "t". Also raised by ftcs if nt is too small for stability.
    TypeError - If n, nt or nt_scale have the wrong type for conv_type.
    """

    if conv_type not in ("xy", "t"):
        raise ValueError(f"conv_type must be 'xy' or 't', got {conv_type!r}")

    is_seq = lambda v: isinstance(v, (list, tuple, np.ndarray))

    if conv_type == "xy":
        if not is_seq(n):
            raise TypeError("n must be a sequence when conv_type='xy'")
        if not isinstance(nt_scale, (int, float, np.number)):
            raise TypeError("nt_scale must be a number when conv_type='xy'")
    else:
        if not isinstance(n, (int, np.integer)):
            raise TypeError("n must be an int when conv_type='t'")
        if not is_seq(nt):
            raise TypeError("nt must be a sequence when conv_type='t'")

    if conv_type == "xy":
        error = np.zeros(len(n))
        nt_used = np.zeros(len(n), dtype=int)
        decay = np.exp(-2 * diffusivity * np.pi**2 * t)        # assumes unit square

        for i in tqdm.tqdm(range(len(n))):
            nt_i = int(np.ceil(nt_scale * n[i] ** 2))
            nt_used[i] = nt_i
            xg, yg = Grid2D(x, y, n[i], n[i])
            h = (x[1] - x[0]) / (n[i] - 1)
            u = initial_condition(xg, yg)
            u_exact = decay * u                                 # before the solver, which may overwrite u
            u_numeric, _ = solver(u, x, y, n[i], n[i], diffusivity, t, nt_i, save_every=nt_i)
            error[i] = error_calculations(u_exact, u_numeric[-1], type=error_type)
            print(f"n={n[i]}, nt={nt_i}, dt={t/nt_i:.2e}, h={h:.2e}: error/h^2 = {error[i]/h**2:.4g}")

    else:
        error = np.zeros(len(nt))
        nt_used = np.asarray(nt, dtype=int)
        h = (x[1] - x[0]) / (n - 1)
        lam_h = 8 * diffusivity * np.sin(np.pi * h / 2) ** 2 / h**2   # assumes unit square

        order = 2 if solver.__name__ == "crank_nicolson" else 1
        label = "error/(dt^2)" if order == 2 else "error/dt"


        for i in tqdm.tqdm(range(len(nt))):
            xg, yg = Grid2D(x, y, n, n)
            dt = t / nt[i]
            u = initial_condition(xg, yg)
            u_ref = np.exp(-lam_h * t) * u
            u_numeric, _ = solver(u, x, y, n, n, diffusivity, t, nt[i], save_every=nt[i])
            error[i] = error_calculations(u_ref, u_numeric[-1], type=error_type)
            print(f"nt={nt[i]}, dt={dt:.2e}: {label} = {error[i]/dt**order:.4g}")

    if conv_type == "xy":
        step = (x[1] - x[0]) / (np.asarray(n) - 1)
        order = 2
        symbol, xlabel = "h", r"Grid spacing $h$"
        title = rf"Spatial convergence ($n_t$ = {nt_scale} $n^2$)"
    else:
        step = t / np.asarray(nt)
        if solver.__name__ == "crank_nicolson":
            order = 2
        else:
            order = 1
        symbol, xlabel = r"\Delta t", r"Time step $\Delta t$"
        title = f"Temporal convergence (n = {n})"

    slope = np.polyfit(np.log(step), np.log(error), 1)[0]
    reference = error[0] * (step / step[0]) ** order
    ylabel = "Max absolute error" if error_type == "max" else r"Relative $L_2$ error"

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(step, error, "o-", label=f"{solver.__name__} (fitted slope {slope:.2f})")
    ax.loglog(step, reference, "k--", label=rf"$O({symbol}^{order})$ reference")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n$D$ = {diffusivity}, $t$ = {t}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    plt.show()

    return step, error, nt_used
