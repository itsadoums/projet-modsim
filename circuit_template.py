import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path
from scipy.interpolate import splev, splprep
from scipy import stats
import pandas as pd
import random
import math

LANE_WIDTH = 3.5      # largeur d'une voie [m]
MEDIAN_WIDTH = 3.0    # largeur du terre-plein central [m]
N_LANES = 2           # nombre de voies par sens
VEH_LENGTH = 5.0      # longueur d'un véhicule [m]
VEH_WIDTH = 1.9       # largeur d'un véhicule [m]

# demi-largeur totale de la route (de l'axe jusqu'au bord extérieur)
HALF_ROAD = MEDIAN_WIDTH / 2 + N_LANES * LANE_WIDTH


# Constantes physique, imposées par l'énoncé

B_MAX = 9
A_MAX = 3
V_MAX = 30

# Géométrie et affichage (template fourni, ne pas modifier)
def lane_offset(direction, lane):
    """Décalage latéral (signé) du centre d'une voie par rapport à l'axe du circuit."""
    d = MEDIAN_WIDTH / 2 + (np.asarray(lane) + 0.5) * LANE_WIDTH
    return -np.asarray(direction) * d

class Circuit:
    """Courbe fermée paramétrée par l'abscisse curviligne s dans [0, L)."""
    def __init__(self, xy, smoothing=0.0, n_samples=4000):
        xy = np.asarray(xy, dtype=float)
        if np.allclose(xy[0], xy[-1]):
            xy = xy[:-1]

        tck, _ = splprep([xy[:, 0], xy[:, 1]], s=smoothing * len(xy), per=1)
        u = np.linspace(0, 1, n_samples, endpoint=False)
        dx, dy = splev(u, tck, der=1)
        s_of_u = np.concatenate([[0], np.cumsum(np.hypot(dx, dy)) / n_samples])
        self.L = s_of_u[-1]
        self.s_grid = np.linspace(0, self.L, n_samples, endpoint=False)
        u_grid = np.interp(self.s_grid, s_of_u, np.append(u, 1.0))
        x, y = splev(u_grid, tck)
        dx, dy = splev(u_grid, tck, der=1)
        ddx, ddy = splev(u_grid, tck, der=2)
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        self.heading = np.unwrap(np.arctan2(dy, dx))
        self.kappa = (np.asarray(dx) * ddy - np.asarray(dy) * ddx) / np.hypot(dx, dy) ** 3

    def _lookup(self, table, s):
        """Valeur de 'table' en s (périodique : s et s+L sont le même point)."""
        return np.interp(np.mod(s, self.L), self.s_grid, table, period=self.L)

    def heading_at(self, s):
        """Angle de la tangente en s. On interpole cos et sin séparément
        pour éviter le saut entre +pi et -pi."""
        return np.arctan2(self._lookup(np.sin(self.heading), s), self._lookup(np.cos(self.heading), s))

    def curvature(self, s):
        """Courbure en s (> 0 si le circuit tourne à gauche)."""
        return self._lookup(self.kappa, s)

    def position(self, s, d=0.0):
        """Point (x, y) à l'abscisse s, décalé latéralement de d (gauche > 0)."""
        theta = self.heading_at(s)
        x = self._lookup(self.x, s) - d * np.sin(theta)
        y = self._lookup(self.y, s) + d * np.cos(theta)
        return x, y

    def lane_metric(self, s, d):
        """Longueur d'une voie décalée de d, par unité de longueur de l'axe : 1 - kappa*d."""
        return 1.0 - self.curvature(s) * d

    def min_radius(self):
        """Plus petit rayon de courbure du circuit."""
        return 1.0 / np.abs(self.kappa).max()

def make_circle(length=600.0):
    R = length / (2 * np.pi)
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    points = np.c_[R * np.cos(t), R * np.sin(t)]
    return Circuit(points)


def make_stadium(straight=300.0, radius=60.0):
    t = np.linspace(-np.pi / 2, np.pi / 2, 40, endpoint=False)
    xs = np.linspace(-straight / 2, straight / 2, 40, endpoint=False)
    bas = np.c_[xs, -radius * np.ones_like(xs)]
    droite = np.c_[straight / 2 + radius * np.cos(t), radius * np.sin(t)]
    haut = np.c_[-xs, radius * np.ones_like(xs)]
    gauche = np.c_[-straight / 2 - radius * np.cos(t), -radius * np.sin(t)]
    return Circuit(np.vstack([bas, droite, haut, gauche]))


def load_csv(path, smoothing=1.0):
    xy = np.loadtxt(path, delimiter=",", comments="#", usecols=(0, 1))
    return Circuit(xy, smoothing)

def place_vehicles(circuit, n_per_lane, layout="uniform", min_gap=2.0, seed=0):
    rng = np.random.default_rng(seed)
    L = circuit.L
    pas = VEH_LENGTH + min_gap

    if n_per_lane * pas > L:
        raise ValueError("Trop de véhicules pour ce circuit")

    s_all, lane_all, dir_all = [], [], []

    for direction in (+1, -1):
        for lane in range(N_LANES):
            if layout == "uniform":
                s = np.linspace(0, L, n_per_lane, endpoint=False)
                s = s + 0.5 * lane * L / n_per_lane
            elif layout == "random":
                espace_libre = L - n_per_lane * pas
                coupures = np.sort(rng.uniform(0, espace_libre, n_per_lane))
                s = coupures + np.arange(n_per_lane) * pas
                s = s + rng.uniform(0, L)
            elif layout == "platoon":
                s = np.arange(n_per_lane) * pas
            else:
                raise ValueError(f"Layout inconnu : {layout}")
            s_all.append(np.mod(s, L))
            lane_all.append(np.full(n_per_lane, lane))
            dir_all.append(np.full(n_per_lane, direction))
    s = np.concatenate(s_all)
    return {"s": s, "v": np.zeros_like(s), "lane": np.concatenate(lane_all), "direction": np.concatenate(dir_all)}

def neighbours(veh, L, lane=None):
    s, direction = veh["s"], veh["direction"]
    N = len(s)
    lane = veh["lane"] if lane is None else np.asarray(lane)
    dist_avant = np.mod(direction[:, None] * (s[None, :] - s[:, None]), L)
    candidat = (direction[:, None] == direction[None, :]) & (veh["lane"][None, :] == lane[:, None])
    candidat[np.arange(N), np.arange(N)] = False
    devant = np.where(candidat, dist_avant, np.inf)
    derriere = np.where(candidat, np.mod(-dist_avant, L), np.inf)
    leader = devant.argmin(axis=1)
    follower = derriere.argmin(axis=1)
    gap_front = devant.min(axis=1) - VEH_LENGTH
    gap_back = derriere.min(axis=1) - VEH_LENGTH
    vide = ~candidat.any(axis=1)
    leader[vide] = -1
    follower[vide] = -1
    return leader, gap_front, follower, gap_back

def vehicle_colors(veh, color_by, v_max):
    if color_by == "speed":
        norm = plt.Normalize(0, v_max)
        return plt.cm.RdYlGn(norm(veh["v"])), norm
    if color_by == "lane":
        orange, bleu = [0.9, 0.5, 0.1, 1], [0.2, 0.5, 0.9, 1]
        return np.where((veh["lane"] == 0)[:, None], [orange], [bleu]), None
    rouge, bleu = [0.85, 0.2, 0.2, 1], [0.2, 0.3, 0.85, 1]
    return np.where((veh["direction"] > 0)[:, None], [rouge], [bleu]), None

def band_path(circuit, d_in, d_out, k):
    """Anneau fermé entre les courbes décalées de d_in*k et d_out*k."""
    s = circuit.s_grid
    x_ext, y_ext = circuit.position(s, d_out * k)
    x_int, y_int = circuit.position(s, d_in * k)
    verts = np.vstack([np.c_[x_ext, y_ext], [[x_ext[0], y_ext[0]]], np.c_[x_int[::-1], y_int[::-1]], [[x_int[-1], y_int[-1]]]])
    codes = ([Path.MOVETO] + [Path.LINETO] * (len(s) - 1) + [Path.CLOSEPOLY]) * 2
    return Path(verts, codes)


def draw_road(ax, circuit, k):
    s = circuit.s_grid
    for sign in (+1, -1):
        bande = band_path(circuit, sign * MEDIAN_WIDTH / 2, sign * HALF_ROAD, k)
        ax.add_patch(PathPatch(bande, fc="0.55", ec="none", zorder=0))
        ax.plot(*circuit.position(s, sign * HALF_ROAD * k), "w-", lw=1, zorder=1)
        ax.plot(*circuit.position(s, sign * MEDIAN_WIDTH / 2 * k), "w-", lw=1, zorder=1)
        for lane in range(1, N_LANES):
            d = sign * (MEDIAN_WIDTH / 2 + lane * LANE_WIDTH) * k
            ax.plot(*circuit.position(s, d), color="w", ls=(0, (4, 6)), lw=0.8, zorder=1)
    median = band_path(circuit, -MEDIAN_WIDTH / 2, MEDIAN_WIDTH / 2, k)
    ax.add_patch(PathPatch(median, fc="#6a9f58", ec="none", zorder=0))
    arrow_len = min(0.04 * circuit.L, 2.5 * HALF_ROAD * k)
    for direction in (+1, -1):
        d = lane_offset(direction, 0.5) * k
        x0, y0 = circuit.position(0.0, d)
        x1, y1 = circuit.position(direction * arrow_len, d)
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color="k", lw=1.5), zorder=5)

def draw_vehicles(ax, circuit, veh, colors, k, label_cars=False):
    s, direction, lane = veh["s"], veh["direction"], veh["lane"]
    s_centre = s - direction * VEH_LENGTH / 2
    xc, yc = circuit.position(s_centre, lane_offset(direction, lane) * k)
    theta = circuit.heading_at(s_centre) + np.where(direction > 0, 0.0, np.pi)
    zoom_veh = max(1.0, k * 0.8)
    coins = 0.5 * zoom_veh * np.array([[-VEH_LENGTH, -VEH_WIDTH],
                                       [ VEH_LENGTH, -VEH_WIDTH],
                                       [ VEH_LENGTH,  VEH_WIDTH],
                                       [-VEH_LENGTH,  VEH_WIDTH]])

    for i in range(len(s)):
        R = np.array([[np.cos(theta[i]), -np.sin(theta[i])], [np.sin(theta[i]),  np.cos(theta[i])]])
        coins_i = coins @ R.T + [xc[i], yc[i]]
        ax.add_patch(Polygon(coins_i, closed=True, fc=colors[i], ec="k", lw=0.5, zorder=3))
        if label_cars:
            ax.annotate(str(i), (xc[i], yc[i]), fontsize=6, ha="center", va="center", zorder=4)

def finish_plot(ax, circuit, veh, color_by, norm, title):
    if color_by == "speed":
        if not hasattr(ax, "_cbar"):
            ax._cbar = ax.figure.colorbar(plt.cm.ScalarMappable(cmap="RdYlGn", norm=norm), ax=ax, shrink=0.5, label="vitesse [m/s]")
    elif color_by == "direction":
        ax.plot([], [], "s", color=[0.85, 0.2, 0.2], mec="k", label="sens +1")
        ax.plot([], [], "s", color=[0.2, 0.3, 0.85], mec="k", label="sens -1")
        ax.legend(loc="upper right", fontsize=8)
    elif color_by == "lane":
        ax.plot([], [], "s", color=[0.9, 0.5, 0.1], mec="k", label="voie 0 (gauche)")
        ax.plot([], [], "s", color=[0.2, 0.5, 0.9], mec="k", label="voie 1 (droite)")
        ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title or f"L = {circuit.L:.0f} m, {len(veh['s'])} véhicules, 2 x {N_LANES} voies")


def plot_schematic(circuit, veh, color_by, v_max, ax, title):
    ax.plot(np.append(circuit.x, circuit.x[0]), np.append(circuit.y, circuit.y[0]), color="0.6", lw=7, solid_capstyle="round", zorder=0)
    ax.plot(circuit.x, circuit.y, color="#6a9f58", lw=1, zorder=1)
    s, direction = veh["s"], veh["direction"]
    x, y = circuit.position(s, lane_offset(direction, veh["lane"]))
    angle = np.degrees(circuit.heading_at(s)) + np.where(direction > 0, 0, 180) - 90
    colors, norm = vehicle_colors(veh, color_by, v_max)
    for i in range(len(s)):
        ax.plot(x[i], y[i], marker=(3, 0, angle[i]), ms=7, color=colors[i], mec="k", mew=0.5, zorder=3)
    finish_plot(ax, circuit, veh, color_by, norm, title)
    ax.text(0.01, 0.01, "vue schématique (voies pas à l'échelle) : utiliser zoom pour les voir", transform=ax.transAxes, fontsize=8, color="0.4")
    return ax

def plot_state(circuit, veh, color_by="direction", v_max=30.0, ax=None, title="", label_cars=False, zoom=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(15, 12))
    ax.clear()
    taille = max(np.ptp(circuit.x), np.ptp(circuit.y))
    k_voulu = taille / 250.0
    k_max = 0.8 * circuit.min_radius() / HALF_ROAD
    if zoom:
        k, schematique = 1.0, False
    else:
        k = max(1.0, min(k_voulu, k_max))
        schematique = k_voulu > 2 * k
    if schematique:
        return plot_schematic(circuit, veh, color_by, v_max, ax, title)
    draw_road(ax, circuit, k)
    colors, norm = vehicle_colors(veh, color_by, v_max)
    draw_vehicles(ax, circuit, veh, colors, k, label_cars)
    finish_plot(ax, circuit, veh, color_by, norm, title)
    if k > 1:
        ax.text(0.01, 0.01, f"largeur de la route dessinée x{k:.1f} (visuel uniquement)", transform=ax.transAxes, fontsize=8, color="0.4")
    if zoom:
        ax.set_xlim(zoom[0], zoom[1])
        ax.set_ylim(zoom[2], zoom[3])
    else:
        ax.autoscale_view()
    return ax


def zoom_box(circuit, s, half_width=60.0):
    """Fenêtre carrée (x0, x1, y0, y1) centrée sur l'abscisse s."""
    x, y = circuit.position(s)
    return (x - half_width, x + half_width, y - half_width, y + half_width)

def print_neighbours_table(veh, L):
    """Tableau des voisins de chaque véhicule (voie propre et voie adjacente)."""
    leader, gap, follower, gap_back = neighbours(veh, L)
    leader_adj, gap_adj, _, _ = neighbours(veh, L, lane=1 - veh["lane"])

    df = pd.DataFrame({
        "sens": veh["direction"],
        "voie": veh["lane"],
        "s [m]": veh["s"],
        "v [m/s]": veh["v"],
        "leader": leader,
        "gap avant [m]": gap,
        "suiveur": follower,
        "gap arrière [m]": gap_back,
        "leader autre voie": leader_adj,
        "gap autre voie [m]": gap_adj,
    })
    df.index.name = "i"

    df["_pos"] = df["sens"] * df["s [m]"]
    df = df.sort_values(["sens", "voie", "_pos"], ascending=[False, True, True]).drop(columns="_pos")
    df = df.replace(np.inf, np.nan)
    cols_gap = ["gap avant [m]", "gap arrière [m]", "gap autre voie [m]"]
    return (df.style.format({"s [m]": "{:.1f}", "v [m/s]": "{:.1f}", **{c: "{:.1f}" for c in cols_gap}}, na_rep="—")
    .background_gradient(subset=cols_gap, cmap="RdYlGn", vmin=0, vmax=60).set_caption("Voisins de chaque véhicule (gap = pare-chocs à pare-chocs)"))


# ---------------------------------------------------------------------------
# Les fonctions communes
# ---------------------------------------------------------------------------


def gaps(positions, L):
    """
    Calcule les écarts entre les pare-chocs

    Paramètre:
        - positions : positions des vehicules [m]
        - L         : longueur du circuit [m]
    
    Return:
        - calculed_gaps : un tableau de valeurs pour les écarts des véhicules [m]
    """
    calculed_gaps = []
    for pos_car in range(len(positions)):
        if pos_car == len(positions) - 1: # si c est le dernier véhicule son leader est le premier
            calculed_gaps.append(positions[0] + L - positions[pos_car] - VEH_LENGTH)
        else: # cas général
            calculed_gaps.append(positions[pos_car+1] - positions[pos_car] - VEH_LENGTH)
    return np.array(calculed_gaps)


def relative_speed(v):
    """
    Calculer la vitesse relative pour chaque véhicule

    Paramères:
        - v : vitesse des vehicules dans l'ordre [m/s]
    
    Return:
        - calculed_speeds :  un tableau de valeurs pour les vitesses de chaque véhicules [m/s]
    """
    calculed_speeds = []
    for pos_car in range(len(v)):
        if pos_car == len(v) - 1: # si c est le dernier véhicule son leader est le premier
            calculed_speeds.append(v[0] - v[pos_car])
        else:# cas général
            calculed_speeds.append(v[pos_car+1] - v[pos_car])
    return np.array(calculed_speeds)


def step(s, v, dt, circuit, params, t=0.0, freinage=None, f=None):
    """
    Fait avancer tous les véhicules d'un pas de temps dt 

    Paramètres: 
    - s       : positions des véhicules [m]
    - v       : vitesse [m/s]
    - dt      : pas de temps [s]
    - circuit : circuit 
    - params  : paramètres de la règle f
    - t       : instant actuel [s]
    - freinage: None ou (t_debut, duree, indice du véhicule) pour S3
    - f       : règle de conduite 

    Return: 
    - s_return : nouvelles positions de des véhicules
    - v_return : nouvelles vitesses des véhicules
    - a_reel   : accélerations réelement appliqués
    - impacts  : listes de vitesses pour chaque colisions
    """
    if f is None:
        f = f1
    # 1. Ce que chaque conducteur perçoit : l'écart avec son leader et la vitesse relative
    gap = gaps(s, circuit.L)    # écart pare-chocs à pare-chocs [m]
    dv = relative_speed(v)     # v_leader - v_suiveur [m/s]

    # 2. Ce que chaque conducteur décide : l'accélération demandée par la règle
    a = np.clip(f(gap, v, dv, params), -B_MAX, A_MAX)    # limites imposées par le simulateur

    # 3. Scénario S3 : le véhicule choisi freine à B_MAX pendant la fenêtre imposée
    if freinage is not None:
        t_debut, duree, i = freinage
        if t_debut <= t < t_debut + duree:
            a[i] = -B_MAX

    # 4. Intégration d'Euler : la vitesse utilise a, la position utilise l'ancienne vitesse    
    v_new = np.clip(v + a * dt, 0, V_MAX) # impose la vitesse à être comprise entre 0 et V_MAX
    a_reel = (v_new - v) / dt # accélération réellement appliquée, après bornage (pour D_max et Ē)
    s_new = s + v * dt  # positions jamais ramenées modulo L (utile pour Q)

    # 5. Si collision : repositionner le suiveur à la vitesse du leader
    s_return, v_return, impacts = handle_collisions(s_new, v_new, circuit.L)
    return s_return, v_return, a_reel, impacts


def handle_collisions(s, v, L):
    """
    Détecter les colisions

    Paramètres:
        - s : positions des véhicules [m] 
        - v : vitesses des véhicules [m/s]
        - L : longueur du circuit [m]
    
    Return:
        - s       : positions corrigées [m]
        - v       : vitesses corrigées [m/s]
        - impacts : tableau d'impact détéctés [m/s]
    """
    gap = gaps(s, L)
    impacts = []                       # vitesses relatives a l'impact
    while np.any(gap < -1e-9):
        for i in range(len(s)):
            if gap[i] < -1e-9:                        # collision ?
                leader = (i + 1) % len(s)               # indice du leader
                impacts.append(v[i] - v[leader]) # vitesse sera positif
                s[i] += gap[i]
                v[i] = v[leader]
        gap = gaps(s, L)
    return s, v, impacts


def simulate(s0_pos, v0, circuit, params, dt=0.1, t_end=600, freinage=None, f=None):
    """
    Simule le traffic pas à pas grâce à step()

    Paramètres:
        - s0_pos   : positions initiales [m]
        - v0       : vitesses initiales [m/s]
        - circuit  : circuit
        - params   : paramètre de f
        - dt       : pas de temps [s]
        - t_end    : temps de fin [s]
        - freinage : None ou (t_debut, duree, indice du véhicule) pour S3
        - f        : règle de conduite 
    
    Return:
        - S       : matrice des positions à chaque étape [m]
        - V       : matrice des vitesses à chaque étape [m/s]
        - A       : matrice des accélerations à chaque étape [m/s²]
        - impacts : liste de tout les impacts depuis le début [m/s]
    """
    n_steps = int(round(t_end / dt)) # nombre de pas

    # Initialiser A, S et V à 0
    A = np.zeros((n_steps, len(s0_pos)))
    S = np.zeros((n_steps + 1, len(s0_pos)))
    V = np.zeros_like(S)
    S[0], V[0] = s0_pos, v0 # état initial
    impacts = []
    for k in range(n_steps):
        S[k+1], V[k+1], A[k], new_impacts = step(S[k], V[k], dt, circuit, params, t=k*dt, freinage=freinage, f=f)  # un pas
        impacts.extend(new_impacts) # cumuler les impacts
    return S, V, A, impacts


# ---------------------------------------------------------------------------
# Les 3 stratégies
# ---------------------------------------------------------------------------


def f1(gap, v, dv, params):
    """
    Règle 1 : Suivi prudent à temps de réaction constant

    L'accélération est proportionnelle à l'écart entre la distance réelle et la 
    distance souhaitée : trop proche (gap < s*) -> on freine, trop loin -> on accélère.
    La règle n'utilise que (gap, v, dv) su véhicule et de son leader.

    Paramètres:
        - gap    : écart pare-chocs à pare-chocs avec le leader [m]
        - v      : vitesse du véhicule [m/s]
        - dv     : vitesse relative v_leader - v [m/s]
        - params : paramètres fixés pour tous les scénarios
            - s0     : distance à l'arrêt [m]
            - T      : temps de réaction (1,8) [s]
            - T2     : temps d'anticipation (2) [s] 
            - k      : intensité de la réaction à l'écart (0,5) [1/s²]

    Return:
        - a : les accélerations [m/s²]
    """
    s0 = params["s0"]
    T = params["T"]
    T2 = params["T2"]
    k = params["k"]

    s_star = np.maximum(s0, s0 + (T * v) - (dv * T2)) # distance souhaitée [m]
    a = k * (gap - s_star)  # [1/s^2] * [m] = [m/s^2]
    return a


def f2(gap, v, dv, params):
    """ 
    Règle 2 : Freinage prudent
    
    Quand on a l'espace et qu'on est au dessus de la distance souhaité, on accélère. Au sinon,
    on freine, mais on ne freine pas de manière brusque (c'est pour ça qu'il y a une limite) sauf en cas d'urgence.

    Paramètres:
        - gap    : les écarts (par-choc à par-choc) entre les voitures [m]
        - v      : la vitesse actuelle des voitures [m/s]
        - dv     : différence de vitesses avec le leader [m/s]
        - params : dico de paramètres fixés
                - s0        : distance de sécurité minimale [m]
                - T         : temps de réaction [s]
                - c         : constante de vitesse pour la stratégie 2 [1/s^2]
                - b_confort : décélération max pour éviter de freiner brusquement [m/s^2]

    Return :
        L'accélération pour chaque voiture sur base des vitesses actuelles.
    
    """
    s0, T, c, b_confort = params["s0"], params["T"], params["c"], params["b_confort"]
    s_desired = s0 + v*T # c'est la distance désiré entre les véhicules
    delta_gap = gap - s_desired # écart réelle

    a = np.zeros(len(gap))
    for i in range(len(gap)):
        if delta_gap[i] >= 0 and dv[i] >= 0: # si au dessus de l'écart voulu et que le leader ne se rapproche pas, on accélère
            a[i] = c * delta_gap[i]
        else:
            if dv[i] >= 0: # le leader ne se rapproche pas, pas besoin de freiner pour lui
                b = 0
            elif gap[i] <= s0: # si sous distance sécurité, on freine à fond
                b = B_MAX
            else: # au sinon, on calcul combien je devrais freiner pour arriver à la même vitesse que leader
                b = dv[i]**2 / (2 * (gap[i] - s0))

            if b > b_confort: # si freinage d'urgence
                a[i] = -b
            else: # sinon on freine, mais sans dépasser le freinage de confort
                a[i] = max(min(c * delta_gap[i], -b), -b_confort)

    return a
    
def f3(gap, v, dv, params):
    """ 
    Règle 3 : Accélération prudente
    
    C'est l'inverse de la règle 2. Ici on se fiche du freinage : on freine autant que nécessaire, 
    sans limite. Par contre, quand on a l'espace et qu'on est au dessus de la distance souhaité, on accélère
    mais jamais plus que l'accélération confortable (pour ne pas être plaqué contre le siège).

    Paramètres:
        - gap    : les écarts (par-choc à par-choc) entre les voitures [m]
        - v      : la vitesse actuelle des voitures [m/s]
        - dv     : différence de vitesses avec le leader [m/s]
        - params : dico de paramètres fixés
                - s0 : distance de sécurité minimale [m]
                - T  : temps de réaction [s]
                - c  : constante de vitesse pour la stratégie 3 [1/s^2]
                - a_confort : accélération confortable maximale [m/s^2]

    Return :
        L'accélération pour chaque voiture sur base des vitesses actuelles.
    
    """
    s0, T, c = params["s0"], params["T"], params["c"] 
    a_confort = params["a_confort"] # ma limite pour rester dans une accélération confortable
    s_desired = s0 + v*T # c'est la distance désiré entre les véhicules
    delta_gap = gap - s_desired # écart réelle

    a = np.zeros(len(gap))
    for i in range(len(gap)):
        if delta_gap[i] >= 0 and dv[i] >= 0: # si au dessus de l'écart voulu et que le leader ne se rapproche pas, on accélère
            a[i] = min(c * delta_gap[i], a_confort) # mais pas plus que l'accélération confortable
        else:
            if dv[i] >= 0: # le leader ne se rapproche pas, pas besoin de freiner pour lui
                b = 0
            elif gap[i] <= s0: # si sous distance sécurité, on freine à fond
                b = B_MAX
            else: # au sinon, on calcul combien je devrais freiner pour arriver à la même vitesse que leader
                b = dv[i]**2 / (2 * (gap[i] - s0))

            a[i] = min(c * delta_gap[i], -b) # on freine autant que nécessaire, le plus fort des deux, sans limite

    return a


# ---------------------------------------------------------------------------
# Les conditions initiales
# ---------------------------------------------------------------------------


def init_uniform(N, L, perturbation=1.0, seed=0):
    """
    Scénario 1: Anneau de Sugiyam 
 
    Paramètres:
        - N            : nombre de véhicules
        - L            : longueur du circuit [m]
        - perturbation : décalage aléatoire maximal de chaque véhicule [m]
        - seed         : graine du générateur aléatoire 
 
    Return:
        - s : positions initiales [m]
        - v : vitesses initiales [m/s]
    """
    s = [] # liste des positions
    gap = L / N # distance entre les voitures qu'on va placer
    count = 0 # nombre de voitures déjà placées
    while count < N:
        s.append(count * gap)
        count += 1

    random.seed(seed)
    for i in range(len(s)):
        s[i] += random.uniform(-perturbation, perturbation) # rajoute un petit décalage sur les positions

    s = np.array(s)
    v = np.zeros(N)
    return s, v


def init_random(N, L, seed=0):
    """
    Scénario 2 : Balayage en densité
 
    Paramètres:
        - N    : nombre de véhicules    
        - L    : longueur du circuit [m]
        - seed : graine du générateur aléatoire
 
    Return:
        - s : positions initiales [m]
        - v : vitesses initiales [m/s]
    """
    length = VEH_LENGTH + 2.0 # c'est l'espace que prend une voiture avec sa taille et une distance de 2 mètres
    space = L - N * length # c'est l'espace libre qu'on doit répartir entre les voitures

    random.seed(seed)
    s = [] # positions des voitures
    count = 0
    while count < N:
        s.append(random.uniform(0, space)) # on tire une position aléatoire pour la voiture
        count += 1
    s.sort() # on range les positions dans l'ordre croissant

    for i in range(len(s)):
        s[i] += i * length # on rajoute petit à petit l'espace qu'on avait enlevé de la variable space, réservé à la taille de la voiture plus son espace

    s = np.array(s)
    v = np.zeros(N)
    return s, v


def init_equilibre(N, L, params):
    """
    Scénario 3 : Freinage d’urgence 
 
    Paramètres:
        - N      : nombre de véhicules
        - L      : longueur du circuit [m]
        - params : paramètres de la règle 
 
    Return:
        - s : positions régulièrement espacées [m]
        - v : vitesses d'équilibre, identiques pour tous [m/s]
    """
    gap = L / N # distance entre deux voitures
    gap_eq = gap - VEH_LENGTH # écart pare-chocs à pare-chocs à l'équilibre
    v_eq = (gap_eq - params["s0"]) / params["T"] # vitesse pour laquelle la règle ne demande aucune accélération

    s = []
    v = []
    count = 0
    while count < N:
        s.append(count * gap) # position de la voiture numéro count
        v.append(v_eq) # tout le monde roule à la même vitesse
        count += 1
    return np.array(s), np.array(v)


# ---------------------------------------------------------------------------
# Les critères d'évaluation
# ---------------------------------------------------------------------------


def debit(S, L, dt=0.1, t_w=300):
    """
    Calculer le débit Q 
 
    Paramètres:
        - S   : matrice des positions [m]
        - L   : longueur du circuit [m]
        - dt  : pas de temps [s]
        - t_w : début de mesure [s]
 
    Return:
        - Q : débit [véh/h]
    """
    line_w = int(round(t_w / dt))   # ligne de depart de mesure
    t_end = (len(S) - 1) * dt    # instant de fin
    distances = S[-1] - S[line_w]   # on soustrait les positions de chaque voiture entre les deux instants
    return 3600 / (L * (t_end - t_w)) * sum(distances) # formule du PDF

def deceleration(A, dt=0.1, t_w=300):
    """
    Calculer les decceleration
 
    Paramètres:
        - A   : matrice des accélérations [m/s²]
        - dt  : pas de temps [s]
        - t_w : début de mesure du temps [s]
 
    Return:
        - d_max      : freinage le plus fort observé [m/s²]
        - d99        : 99e centile de freinage [m/s]
        - saturation : pourcentage du nombre de voitures qui freines a fond
    """
    line_w = int(round(t_w / dt)) # ligne de depart de mesure
    list_freinage = []

    for line in range(line_w, len(A)): # on garde toutes les valeurs de freinages dans une liste
        for f_voiture in A[line]:
            list_freinage.append(max(0, -f_voiture)) # freinage en positif, 0 si on ne freine pas

    indice99 = math.ceil(len(list_freinage) * (99/100)) - 1 # on calcul le 99e centile de freinage
    list_freinage.sort()

    count = 0
    for elem in list_freinage : # on calcul le nombre de freinage max
        if round(elem, 6) >= B_MAX : count += 1

    d_max = list_freinage[-1]
    d99 = list_freinage[indice99]
    saturation = count / len(list_freinage)

    return d_max, d99 , saturation

def e_distance(S, V, A, k, L):
    """
    Calcul de l'écart normalisé entre l'état du système et l'équilibre homogène 
    
    Paramètres:
        - S : matrice des positions [m]
        - V : matrice des vitesses [m/s]
        - A : matrice des accélérations [m/s²]
        - k : indice de la ligne qu on calcul
        - L : longueur du circuit [m]
 
    Return:
        - E : distance à l'équilibre
    """
    N = len(S[0])
    s_e = L / N - VEH_LENGTH 
    gap = gaps(S[k], L)
    line_speed = V[k]
    average_speed = (sum(line_speed) / len(line_speed))
    line_a = A[k]

    total = 0
    for i in range(N):
        term_1 = (gap[i] - s_e) / s_e
        term_2 = (line_speed[i] - average_speed) / max(average_speed,1)
        term_3 = line_a[i] / A_MAX
        total += term_1**2 + term_2**2 + term_3**2

    return math.sqrt(total / N)

def average_e(S, V, A, L, dt=0.1, t_w=300):
    """
    Calcul l'équilibre moyen

    Paramètres:
        - S : matrice des positions [m]
        - V : matrice des vitesses [m/s]
        - A : matrice des accélérations [m/s²]
        - L : longueur du circuit [m]
        - dt  : pas de temps [s]
        - t_w : début de mesure du temps [s]
    
    Return:
        - average : équilibre moyen
        - distance : listes des équilibres
    """
    line_w = int(round(t_w / dt))   # ligne qui correspond au depart de mesure

    distances = []
    for t in range(len(A)):
        distances.append(e_distance(S, V, A, t, L))

    new_distances = distances[line_w:] # la partie de la liste qu'on regarde
    average = sum(new_distances) / len(new_distances)

    return average, distances

def convergence_time(E, eps, dt=0.1):
    """
    Calcul le temps de convergence

    Paramètres:
        - E   : liste des équilibre
        - eps : épsilon
        - dt  : pas de temps [s]
       
    Return:
        - c_t : temps de convergence [s]
    """
    i = None
    for j in range(len(E)): # on garde la dernière fois ou elle divergait
        if E[j] >= eps:
            i = j

    c_t = 0
    if i == len(E) - 1: # elle ne converge pas
        c_t = float('inf')
    elif i == None: # elle ne diverge pas
        c_t = 0
    else :
        c_t = (i+1) * dt
    return c_t # on le convertit en secondes


def evaluate(S, V, A, impacts, L, t_w=300, dt=0.1, eps=[0.01, 0.05, 0.1]):
    """
    Evaluer une simulation
 
    Paramètres:
        - S       : matrice des positions [m]
        - V       : matrice des vitesses [m/s]
        - A       : matrice des accélérations [m/s^2]
        - impacts : liste des collision [m/s]
        - L       : longueur du circuit [m]
        - t_w     : début de mesure [s]
        - dt      : pas de temps [s]
        - eps     : liste de seuil de convergence pour t_eps
 
    Return:
        - dico : dictionnaire des critères d'évaluation
    """
    a_e, E = average_e(S, V, A, L, dt, t_w)
    d_max, d99, sat = deceleration(A, dt, t_w)

    total_impacts = 0
    impacts_max = 0

    for i in impacts:
        total_impacts += i
        if i > impacts_max:
            impacts_max = i

    average_impacts = 0
    if len(impacts) > 0:
        average_impacts = total_impacts / len(impacts)

    results = {
        "Q": debit(S, L, dt, t_w),             
        "C": len(impacts),
        "average_v_impact": average_impacts,
        "max_v_impact": impacts_max,                            
        "D_max": d_max, 
        "D99": d99, 
        "saturation": sat,  
        "E_moyen": a_e,
    }

    for e in eps : # on rajoute temps de convergence pour les epsilons dans les résultats
        results["t_eps_" + str(e)] = convergence_time(E, e, dt)

    return results


# ---------------------------------------------------------------------------
# Lancement de la simulation
# ---------------------------------------------------------------------------

def main(n_seeds=20):
    """
        Moteur de la simulation
    
        Paramètres:
            - n_seeds : le nombre de seed à simuler
    
        Return:
            - results : les résultats de la simulation
        """
    params = {"s0": 2, "T": 1.8, "T2": 2, "k": 0.5, "c": 0.5, "a_confort": 1.5, "b_confort": 2.5}
    circle = make_circle(230)
    stadium = make_stadium()

    all_scenario = [("S1", circle, 22, n_seeds),
                ("S2", stadium, 10, n_seeds),
                ("S2", stadium, 20, n_seeds),
                ("S2", stadium, 30, n_seeds),
                ("S2", stadium, 40, n_seeds),
                ("S2", stadium, 50, n_seeds),
                ("S2", stadium, 60, n_seeds),
                ("S2", stadium, 70, n_seeds),
                ("S2", stadium, 80, n_seeds),
                ("S2", stadium, 90, n_seeds),
                ("S2", stadium, 100, n_seeds),
                ("S2", stadium, 110, n_seeds),
                ("S2", stadium, 120, n_seeds),
                ("S2", stadium, 130, n_seeds),
                ("S2", stadium, 139, n_seeds),
                ("S3", stadium, 40, 1)
               ]

    results = []
    for f in [f1, f2, f3]:
        for name, circuit, N, seeds in all_scenario:

            # on lance le scénario
            sceanrio_played = []
            for seed in range(seeds):
                freinage = None
                t_w = 300

                # on initialise selon le scénario
                if name == "S1":
                    s, v = init_uniform(N, circuit.L, seed=seed)
                elif name == "S2":
                    s, v = init_random(N, circuit.L, seed=seed)
                else:
                    s, v = init_equilibre(N, circuit.L, params)
                    freinage = (200, 3, 0) # (moment ou véhicule freine, durée freinage, indice véhicule)
                    t_w = 200
                
                # on le simule puis on ajoute son évaluation à la liste
                S, V, A, impacts = simulate(s, v, circuit, params, freinage=freinage, f=f)
                sceanrio_played.append(evaluate(S, V, A, impacts, circuit.L, t_w=t_w))

            # on résume le résultat de ce scénario, on calcule une moyenne par critère d'évaluation
            simu = {"f": f.__name__, "scenario": name, "N": N}
            for s in sceanrio_played[0]:
                # on garde les valeurs finies, un inf (pas de convergence) fausserait la moyenne
                values = []
                for r in sceanrio_played:
                    # on vérifie que le résultat n'est pas un infini
                    if r[s] not in [float("inf"), float("-inf")]:
                        values.append(r[s])

                average = float("inf")
                if len(values) > 0:
                    average = sum(values) / len(values)

                # calcul de l'intervalle de confiance
                low, high = stats.t.interval(0.95, len(values) - 1, loc=average, scale=stats.sem(values))
                margin = high - average
                simu[s] = (average, margin)
            results.append(simu)

    rows = []
    for line in results:
        row = {}
        row["stratégie"] = line["f"]
        row["scénario"] = line["scenario"]
        row["N"] = line["N"]
        row["Q"] = round(line["Q"][0], 3)
        row["intervalle confiance Q"] = round(line["Q"][1], 3)
        row["C"] = round(line["C"][0], 3)
        row["intervalle confiance C"] = round(line["C"][1], 3)
        row["moyenne vitesse dans un accident"] = round(line["average_v_impact"][0], 3)
        row["intervalle confiance moyenne vitesse dans un accident"] = round(line["average_v_impact"][1], 3)
        row["vitesse maximale dans un accident"] = round(line["max_v_impact"][0], 3)
        row["intervalle confiance vitesse maximale dans un accident"] = round(line["max_v_impact"][1], 3)
        row["D_max"] = round(line["D_max"][0], 3)
        row["intervalle confiance D_max"] = round(line["D_max"][1], 3)
        row["D99"] = round(line["D99"][0], 3)
        row["intervalle confiance D99"] = round(line["D99"][1], 3)
        row["saturation"] = round(line["saturation"][0], 3)
        row["intervalle confiance saturation"] = round(line["saturation"][1], 3)
        row["E moyen"] = round(line["E_moyen"][0], 3)
        row["intervalle confiance E moyen"] = round(line["E_moyen"][1], 3)
        row["temps de convergence pour eps = 0.01"] = round(line["t_eps_0.01"][0], 3)
        row["intervalle confiance temps de convergence pour eps = 0.01"] = round(line["t_eps_0.01"][1], 3)
        row["temps de convergence pour eps = 0.05"] = round(line["t_eps_0.05"][0], 3)
        row["intervalle confiance temps de convergence pour eps = 0.05"] = round(line["t_eps_0.05"][1], 3)
        row["temps de convergence pour eps = 0.1"] = round(line["t_eps_0.1"][0], 3)
        row["intervalle confiance temps de convergence pour eps = 0.1"] = round(line["t_eps_0.1"][1], 3)
        rows.append(row)

    # on écrit le fichier csv qui contient les résultats
    pd.DataFrame(rows).to_csv("resultats.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    
    return results

def get_data(results, name, title):
    """
    Récupère les données qu'on va afficher dans les graphiques

    Paramètres:
        - results : résultats de la simualation
        - name    : nom de la stratégie
        - title   : le critère qu'on examine

    Return:
        - n_values       : les valeurs de N
        - average_values : les moyennes correspondantes
        - margin_values  : les marges de l'intervalle de confiance correspondantes
    """
    n_values = []
    average_values = []
    margin_values = []
    for line in results:
        if line["f"] == name and line["scenario"] == "S2":
            average, margin = line[title]
            # pas de point si pas convergé
            if average == float("inf"):
                average = float("nan")
            n_values.append(line["N"])
            average_values.append(average)
            margin_values.append(margin)
    return n_values, average_values, margin_values

def better(a1, a2, b1, b2):
    """
    Renvoi True si a est meilleur que b

    Paramètres:
        - a1 : Q de a [véh/h]
        - a2 : D99 de a [m/s²]
        - b1 : Q de b [véh/h]
        - b2 : D99 de b [m/s²]
    
    Return:
        - True  : si a meilleur que b
        - False : si non 
    """
    if ((a1 >= b1) and (a2 < b2)) or ((a1 > b1) and (a2 <= b2)):
        return True
    return False

def front(points):
    """
    Récupère les points dominants 

    Paramètres:
        - points : tout les points des scénarios

    Return:
        - result: les points dominants 
    """
    result = []
    for p in points:
        flag = True
        for other_p in points:
            if (p == other_p):
                pass
            if better(other_p[0], other_p[1], p[0] ,p[1]):
                flag = False
        if flag == True:
            result.append(p)
    return result

def get_points(result):
    """
    Récupère les points des scénarios

    Paramètres:
        - result : resultat de la génération de tout les scénarios

    Return:
        - points: tout les points extrait des scénarios
    """
    points = []
    for r in result:
        if (r["scenario"] == "S2") and (r["C"][0] == 0):
            p = (r["Q"][0],r["D99"][0],r["f"],r["N"])
            points.append(p)
    return points

def tracer(results):
    """
    Trace un graphe par critère d'évaluation (scénario S2)

    Paramètres:
        - results : résultats de la simualation
    """
    # schéma du débit
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "Q")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "Q")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "Q")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma du débit de la circulation (S2)")
    plt.xlabel("N")
    plt.ylabel("Q [véh/h]")
    plt.legend()
    plt.grid()
    plt.savefig("S2_Q.png")

    # schéma des collisions
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "C")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "C")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "C")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma sur le nombre de collisions (S2)")
    plt.xlabel("N")
    plt.ylabel("C")
    plt.legend()
    plt.grid()
    plt.savefig("S2_C.png")

    # schéma des décélérations maximales
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "D_max")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "D_max")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "D_max")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma de la décélération maximale (S2)")
    plt.xlabel("N")
    plt.ylabel("$D_{max}$ [m/s²]")
    plt.legend()
    plt.grid()
    plt.savefig("S2_D_max.png")

    # schéma du 99e centile
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "D99")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "D99")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "D99")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma du 99e centile de décélération (S2)")
    plt.xlabel("N")
    plt.ylabel("$D_{99}$ [m/s²]")
    plt.legend()
    plt.grid()
    plt.savefig("S2_D99.png")

    # schéma de saturation
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "saturation")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "saturation")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "saturation")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma de la saturation (S2)")
    plt.xlabel("N")
    plt.ylabel("saturation")
    plt.legend()
    plt.grid()
    plt.savefig("S2_saturation.png")

    # schéma des distances moyennes à l'équilibre
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "E_moyen")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "E_moyen")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "E_moyen")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma de la distance moyenne à l'équilibre (S2)")
    plt.xlabel("N")
    plt.ylabel("distance moyenne e")
    plt.legend()
    plt.grid()
    plt.savefig("S2_E_moyen.png")

    # schéma de convergence eps = 0.01
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "t_eps_0.01")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "t_eps_0.01")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "t_eps_0.01")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma du temps de convergence eps = 0.01 (S2)")
    plt.xlabel("N")
    plt.ylabel(r"$t_{\varepsilon}$ [s]")
    plt.legend()
    plt.grid()
    plt.savefig("S2_t_eps_0.01.png")
    
    # schéma de convergence eps = 0.05
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "t_eps_0.05")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "t_eps_0.05")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "t_eps_0.05")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma du temps de convergence eps = 0.05 (S2)")
    plt.xlabel("N")
    plt.ylabel(r"$t_{\varepsilon}$ [s]")
    plt.legend()
    plt.grid()
    plt.savefig("S2_t_eps_0.05.png")

    # schéma de convergence eps = 0.1
    plt.figure()
    n_values, average_values, margin_values = get_data(results, "f1", "t_eps_0.1")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="blue", marker="o", label="f1")
    n_values, average_values, margin_values = get_data(results, "f2", "t_eps_0.1")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="orange", marker="o", label="f2")
    n_values, average_values, margin_values = get_data(results, "f3", "t_eps_0.1")
    plt.errorbar(n_values, average_values, yerr=margin_values, capsize=4, color="green", marker="o", label="f3")
    plt.title("Schéma du temps de convergence eps = 0.1 (S2)")
    plt.xlabel("N")
    plt.ylabel(r"$t_{\varepsilon}$ [s]")
    plt.legend()
    plt.grid()
    plt.savefig("S2_t_eps_0.1.png")

    # shéma du front de Pareto 
    points = get_points(results)
    front_pareto = front(points)
    plt.figure()
    for f, color in [("f1", "blue"), ("f2", "orange"), ("f3", "green")]:
        x_points=[]
        y_points=[]
        for p in points:
            if p[2] == f:
                x_points.append(p[1])
                y_points.append(p[0])
        plt.scatter(x_points,y_points,color=color,label=f)
    front_pareto.sort(key=lambda p: p[1])
    x_front = []
    y_front = []
    for p in front_pareto:
        x_front.append(p[1])
        y_front.append(p[0])
    plt.plot(x_front, y_front, "k--o", label="front de Pareto")
    plt.title("Graphe front de Pareto")
    plt.xlabel("D99 [m/s²]")
    plt.ylabel("Q [véh/h]")
    plt.legend()
    plt.grid()
    plt.savefig("S2_front_pareto.png")

    plt.show()


if __name__ == "__main__":
    results = main(n_seeds=20)
    tracer(results)
    for line in results:
        print(line["f"], line["scenario"], line["N"], line["Q"], line["C"])