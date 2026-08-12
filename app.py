from collections import defaultdict

import numpy as np
import pandas as pd
import streamlit as st


UP = (-1, 0)
DOWN = (1, 0)
LEFT = (0, -1)
RIGHT = (0, 1)

ACTION_NAMES = {
    UP: "Arriba",
    DOWN: "Abajo",
    LEFT: "Izquierda",
    RIGHT: "Derecha",
}

ARROWS = {
    UP: "↑",
    DOWN: "↓",
    LEFT: "←",
    RIGHT: "→",
}


class WarehouseMDP:
    def __init__(
        self,
        living_reward=-1.0,
        gamma=0.9,
        normal_forward_prob=0.9,
        slippery_forward_prob=0.6,
    ):
        self.height = 5
        self.width = 6

        self.start = (0, 0)
        self.walls = {(0, 3), (1, 1), (2, 4), (4, 2)}
        self.slippery_states = {(1, 2), (2, 1), (3, 3)}

        self.terminal_states = {
            (0, 5): 10.0,
            (2, 2): 2.0,
            (3, 5): -10.0,
        }

        self.danger_states = {
            (1, 4): -3.0,
            (4, 1): -3.0,
        }

        self.living_reward = float(living_reward)
        self.gamma = float(gamma)
        self.normal_forward_prob = float(normal_forward_prob)
        self.slippery_forward_prob = float(slippery_forward_prob)
        self.actions = [UP, DOWN, LEFT, RIGHT]

    def is_valid_state(self, state):
        row, col = state
        inside_grid = 0 <= row < self.height and 0 <= col < self.width
        return inside_grid and state not in self.walls

    def states(self):
        return [
            (row, col)
            for row in range(self.height)
            for col in range(self.width)
            if self.is_valid_state((row, col))
        ]

    def is_terminal(self, state):
        return state in self.terminal_states

    def get_reward(self, state):
        if state in self.terminal_states:
            return self.terminal_states[state]
        if state in self.danger_states:
            return self.danger_states[state]
        return self.living_reward

    def get_transition_probs(self, state, action):
        if self.is_terminal(state):
            return [(state, 1.0)]

        forward_prob = (
            self.slippery_forward_prob
            if state in self.slippery_states
            else self.normal_forward_prob
        )
        side_prob = (1.0 - forward_prob) / 2.0

        transitions = [
            (action, forward_prob),
            (turn_left(action), side_prob),
            (turn_right(action), side_prob),
        ]

        probabilities = defaultdict(float)
        for movement, probability in transitions:
            next_state = move(state, movement)
            if not self.is_valid_state(next_state):
                next_state = state
            probabilities[next_state] += probability

        return list(probabilities.items())


def turn_left(action):
    row_delta, col_delta = action
    return (-col_delta, row_delta)


def turn_right(action):
    row_delta, col_delta = action
    return (col_delta, -row_delta)


def move(state, action):
    return (state[0] + action[0], state[1] + action[1])


def expected_next_value(grid, state, action, values):
    return sum(
        probability * values[next_state]
        for next_state, probability in grid.get_transition_probs(state, action)
    )


def best_action(grid, state, values):
    return max(
        grid.actions,
        key=lambda action: expected_next_value(grid, state, action, values),
    )


def value_iteration(grid, threshold=1e-4, max_iter=10_000):
    values = {state: 0.0 for state in grid.states()}

    for iteration in range(1, max_iter + 1):
        delta = 0.0
        new_values = values.copy()

        for state in grid.states():
            if grid.is_terminal(state):
                new_values[state] = grid.get_reward(state)
            else:
                action_values = [
                    expected_next_value(grid, state, action, values)
                    for action in grid.actions
                ]
                new_values[state] = grid.get_reward(state) + grid.gamma * max(action_values)

            delta = max(delta, abs(new_values[state] - values[state]))

        values = new_values
        if delta < threshold:
            return values, iteration

    return values, max_iter


def extract_policy(grid, values):
    return {
        state: best_action(grid, state, values)
        for state in grid.states()
        if not grid.is_terminal(state)
    }


def policy_evaluation(grid, policy, threshold=1e-4, max_iter=10_000):
    values = {state: 0.0 for state in grid.states()}

    for iteration in range(1, max_iter + 1):
        delta = 0.0
        new_values = values.copy()

        for state in grid.states():
            if grid.is_terminal(state):
                new_values[state] = grid.get_reward(state)
            else:
                action = policy[state]
                expected_value = expected_next_value(grid, state, action, values)
                new_values[state] = grid.get_reward(state) + grid.gamma * expected_value

            delta = max(delta, abs(new_values[state] - values[state]))

        values = new_values
        if delta < threshold:
            return values, iteration

    return values, max_iter


def policy_improvement(grid, values):
    return extract_policy(grid, values)


def policy_iteration(grid, threshold=1e-4, max_iter=100):
    policy = {
        state: RIGHT
        for state in grid.states()
        if not grid.is_terminal(state)
    }
    history = []

    for iteration in range(1, max_iter + 1):
        values, eval_iterations = policy_evaluation(grid, policy, threshold)
        new_policy = policy_improvement(grid, values)
        changes = sum(
            policy[state] != new_policy[state]
            for state in policy
        )
        history.append(
            {
                "iteracion": iteration,
                "iteraciones_evaluacion": eval_iterations,
                "cambios_politica": changes,
            }
        )

        policy = new_policy
        if changes == 0:
            return policy, values, history

    return policy, values, history


def validate_transition_distributions(grid):
    for state in grid.states():
        for action in grid.actions:
            total = sum(probability for _, probability in grid.get_transition_probs(state, action))
            if not np.isclose(total, 1.0):
                return False, state, action, total
    return True, None, None, 1.0


def cell_label(grid, state, values=None, policy=None):
    if state in grid.walls:
        return "PARED"
    if state == grid.start:
        prefix = "START"
    elif state in grid.terminal_states:
        prefix = f"Terminal {grid.get_reward(state):+.0f}"
    elif state in grid.danger_states:
        prefix = "-3"
    elif state in grid.slippery_states:
        prefix = "Resbaloso"
    else:
        prefix = "Normal"

    details = []
    if values is not None:
        details.append(f"V={values[state]:+.2f}")
    if policy is not None and state in policy:
        details.append(ARROWS[policy[state]])

    return prefix if not details else f"{prefix}<br>{' | '.join(details)}"


def grid_dataframe(grid, values=None, policy=None):
    return pd.DataFrame(
        [
            [
                cell_label(grid, (row, col), values, policy)
                for col in range(grid.width)
            ]
            for row in range(grid.height)
        ],
        index=[f"fila {row}" for row in range(grid.height)],
        columns=[f"col {col}" for col in range(grid.width)],
    )


def values_dataframe(grid, values):
    return pd.DataFrame(
        [
            {
                "estado": state,
                "tipo": state_type(grid, state),
                "recompensa R(s)": grid.get_reward(state),
                "valor V(s)": values[state],
            }
            for state in grid.states()
        ]
    )


def policy_dataframe(grid, policy, values):
    rows = []
    for state in grid.states():
        rows.append(
            {
                "estado": state,
                "tipo": state_type(grid, state),
                "recompensa R(s)": grid.get_reward(state),
                "valor V(s)": values[state],
                "accion optima": "Terminal" if grid.is_terminal(state) else ACTION_NAMES[policy[state]],
                "simbolo": "T" if grid.is_terminal(state) else ARROWS[policy[state]],
            }
        )
    return pd.DataFrame(rows)


def transition_dataframe(grid, state, action):
    return pd.DataFrame(
        [
            {
                "estado siguiente": next_state,
                "probabilidad": probability,
                "recompensa R(s')": grid.get_reward(next_state),
                "tipo": state_type(grid, next_state),
            }
            for next_state, probability in grid.get_transition_probs(state, action)
        ]
    )


def state_type(grid, state):
    if state in grid.walls:
        return "pared"
    if state == grid.start:
        return "inicio"
    if state in grid.terminal_states:
        return "terminal"
    if state in grid.danger_states:
        return "peligro no terminal"
    if state in grid.slippery_states:
        return "piso resbaloso"
    return "normal"


def find_living_reward_switch(base_gamma, slippery_forward_prob):
    rewards = np.linspace(-3.0, 0.5, 351)
    previous_action = None
    switches = []

    for reward in rewards:
        grid = WarehouseMDP(
            living_reward=reward,
            gamma=base_gamma,
            slippery_forward_prob=slippery_forward_prob,
        )
        values, _ = value_iteration(grid)
        policy = extract_policy(grid, values)
        action = policy[grid.start]

        if previous_action is not None and action != previous_action:
            switches.append((reward, previous_action, action))
        previous_action = action

    return switches


def render_grid_html(grid, values, policy):
    rows = []
    for row in range(grid.height):
        cells = []
        for col in range(grid.width):
            state = (row, col)
            css_class = css_class_for_state(grid, state)
            label = cell_label(grid, state, values, policy)
            cells.append(f"<td class='{css_class}'>{label}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table class='warehouse-grid'>{''.join(rows)}</table>"


def css_class_for_state(grid, state):
    if state in grid.walls:
        return "wall"
    if state == grid.start:
        return "start"
    if state in grid.terminal_states and grid.get_reward(state) > 0:
        return "terminal-good"
    if state in grid.terminal_states:
        return "terminal-bad"
    if state in grid.danger_states:
        return "danger"
    if state in grid.slippery_states:
        return "slippery"
    return "normal"


st.set_page_config(
    page_title="Warehouse MDP",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Robot de entregas en un almacén")
st.caption("MDP resuelto con Value Iteration y Policy Iteration")

with st.sidebar:
    st.header("Parametros")
    living_reward = st.slider(
        "Costo por paso R(s)",
        min_value=-3.0,
        max_value=0.5,
        value=-1.0,
        step=0.1,
    )
    gamma = st.slider("Gamma", min_value=0.50, max_value=0.99, value=0.90, step=0.01)
    slippery_forward_prob = st.slider(
        "Probabilidad de avanzar en piso resbaloso",
        min_value=0.30,
        max_value=0.90,
        value=0.60,
        step=0.05,
    )
    threshold = st.number_input(
        "Theta",
        min_value=1e-8,
        max_value=1e-2,
        value=1e-4,
        format="%.8f",
    )

grid = WarehouseMDP(
    living_reward=living_reward,
    gamma=gamma,
    slippery_forward_prob=slippery_forward_prob,
)

valid, bad_state, bad_action, total = validate_transition_distributions(grid)
values_vi, iterations_vi = value_iteration(grid, threshold=threshold)
policy_vi = extract_policy(grid, values_vi)
policy_pi, values_pi, history = policy_iteration(grid, threshold=threshold)
same_policy = policy_vi == policy_pi

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
metric_1.metric("Estados transitables", len(grid.states()))
metric_2.metric("Value Iteration", f"{iterations_vi} iteraciones")
metric_3.metric("Policy Iteration", f"{len(history)} mejoras")
metric_4.metric("Politicas iguales", "Si" if same_policy else "No")

if valid:
    st.success("Todas las distribuciones de transicion T(s,a,.) suman 1.")
else:
    st.error(
        f"La transicion falla en estado {bad_state}, accion {ACTION_NAMES[bad_action]}: suma {total:.6f}."
    )

if not same_policy:
    st.warning("Los algoritmos no devolvieron la misma politica con los parametros actuales.")

tab_map, tab_tables, tab_transitions, tab_experiments, tab_answers = st.tabs(
    [
        "Mapa y politica",
        "Valores",
        "Transiciones",
        "Experimentos",
        "Interpretacion",
    ]
)

with tab_map:
    st.subheader("Mapa del almacen")
    st.markdown(
        """
        <style>
        table.warehouse-grid {
            width: 100%;
            border-collapse: collapse;
            table-layout: fixed;
        }
        table.warehouse-grid td {
            border: 1px solid #8a8f98;
            height: 92px;
            text-align: center;
            vertical-align: middle;
            font-weight: 650;
            line-height: 1.25;
        }
        .wall { background: #475569; color: white; }
        .start { background: #dbeafe; color: #1e3a8a; }
        .terminal-good { background: #dcfce7; color: #166534; }
        .terminal-bad { background: #fee2e2; color: #991b1b; }
        .danger { background: #ffedd5; color: #9a3412; }
        .slippery { background: #fef3c7; color: #92400e; }
        .normal { background: #f8fafc; color: #334155; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(render_grid_html(grid, values_vi, policy_vi), unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.write("Politica por Value Iteration")
        st.dataframe(
            grid_dataframe(grid, values_vi, policy_vi),
            use_container_width=True,
            hide_index=False,
        )
    with col_b:
        st.write("Politica por Policy Iteration")
        st.dataframe(
            grid_dataframe(grid, values_pi, policy_pi),
            use_container_width=True,
            hide_index=False,
        )

with tab_tables:
    st.subheader("Tabla de valores y acciones optimas")
    st.dataframe(
        policy_dataframe(grid, policy_vi, values_vi).style.format(
            {"recompensa R(s)": "{:+.2f}", "valor V(s)": "{:+.4f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Historia de Policy Iteration")
    st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)

with tab_transitions:
    st.subheader("Inspeccion de T(s,a,s')")
    col_state, col_action = st.columns(2)
    with col_state:
        state = st.selectbox(
            "Estado actual",
            options=grid.states(),
            index=grid.states().index(grid.start),
            format_func=lambda item: f"{item} - {state_type(grid, item)}",
        )
    with col_action:
        action = st.selectbox(
            "Accion",
            options=grid.actions,
            format_func=lambda item: f"{ARROWS[item]} {ACTION_NAMES[item]}",
        )
    st.dataframe(
        transition_dataframe(grid, state, action).style.format(
            {"probabilidad": "{:.3f}", "recompensa R(s')": "{:+.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

with tab_experiments:
    st.subheader("Experimentos del laboratorio")
    exp_a = WarehouseMDP(living_reward=-0.1, gamma=0.9, slippery_forward_prob=0.6)
    exp_a_values, _ = value_iteration(exp_a)
    exp_a_policy = extract_policy(exp_a, exp_a_values)

    exp_b = WarehouseMDP(living_reward=-1.0, gamma=0.9, slippery_forward_prob=0.4)
    exp_b_values, _ = value_iteration(exp_b)
    exp_b_policy = extract_policy(exp_b, exp_b_values)

    exp_c = WarehouseMDP(living_reward=-1.0, gamma=0.99, slippery_forward_prob=0.6)
    exp_c_values, _ = value_iteration(exp_c)
    exp_c_policy = extract_policy(exp_c, exp_c_values)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.write("A: living_reward = -0.1")
        st.metric("Accion desde START", ACTION_NAMES[exp_a_policy[exp_a.start]])
        st.dataframe(grid_dataframe(exp_a, exp_a_values, exp_a_policy), use_container_width=True)
    with col_b:
        st.write("B: piso resbaloso 0.40")
        st.metric("Accion desde START", ACTION_NAMES[exp_b_policy[exp_b.start]])
        st.dataframe(grid_dataframe(exp_b, exp_b_values, exp_b_policy), use_container_width=True)
    with col_c:
        st.write("C: gamma = 0.99")
        st.metric("Accion desde START", ACTION_NAMES[exp_c_policy[exp_c.start]])
        st.dataframe(grid_dataframe(exp_c, exp_c_values, exp_c_policy), use_container_width=True)

    switches = find_living_reward_switch(gamma, slippery_forward_prob)
    if switches:
        switch_rows = [
            {
                "living_reward aproximado": reward,
                "accion anterior": ACTION_NAMES[old],
                "accion nueva": ACTION_NAMES[new],
            }
            for reward, old, new in switches
        ]
        st.write("Cambios aproximados de politica desde START")
        st.dataframe(
            pd.DataFrame(switch_rows).style.format({"living_reward aproximado": "{:+.2f}"}),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No aparece un cambio de accion inicial en el rango explorado [-3.0, 0.5].")

with tab_answers:
    start_action = ACTION_NAMES[policy_vi[grid.start]]
    st.subheader("Respuestas guia")
    st.markdown(
        f"""
        1. Desde START la accion optima inicial es **{start_action}**. Con los parametros base,
        el robot prefiere llegar a la recompensa terminal que maximiza el retorno esperado,
        no simplemente a la recompensa nominal mas grande.

        2. Una recompensa menor puede ser optima cuando esta mas cerca, es mas segura o evita
        acumular muchos costos por paso y riesgos de transicion.

        3. El piso resbaloso cambia decisiones en estados donde una desviacion puede acercar al robot
        a paredes, peligros o terminales negativos. Por eso T(s,a,s') depende del estado actual.

        4. El costo por paso `-1` penaliza rutas largas. Con menos costo por paso, el robot puede
        volverse mas paciente y aceptar caminos mas largos hacia `+10`.

        5. T(s,a,s') no usa probabilidades iguales para todos los estados porque los estados normales
        avanzan con probabilidad `0.90`, mientras los resbalosos usan la probabilidad configurada
        y reparten el resto entre desviaciones laterales.
        """
    )
