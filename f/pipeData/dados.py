# requirements:
# rich>=13.0.0

import random
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

console = Console()


def lanzar_dado() -> int:
    return random.randint(1, 6)


def dado_emoji(valor: int) -> str:
    return ["⚀", "⚁", "⚂", "⚃", "⚄", "⚅"][valor - 1]


def mostrar_mesa(mesa: int, dinero: dict, ronda: int):
    table = Table(title=f"🎲 Ronda {ronda} — Guayabita", box=box.ROUNDED, title_style="bold cyan")
    table.add_column("Jugador", style="bold yellow")
    table.add_column("Saldo", justify="right", style="green")
    for jugador, saldo in dinero.items():
        table.add_row(jugador, f"${saldo}")
    table.add_row("[bold]Mesa[/]", f"[bold]${mesa}[/]", style="bold magenta")
    console.print(table)


def ronda(jugador: str, case: int, ronda_num: int) -> dict:
    console.print(Panel(f"[bold cyan]Turno de {jugador}[/]", box=box.MINIMAL))

    primero = lanzar_dado()
    console.print(f"  🎲 [bold]Primer tiro:[/] {dado_emoji(primero)} [bold]{primero}[/]")

    if primero in (1, 6):
        emoji = "😱" if primero == 1 else "💀"
        console.print(f"  {emoji} [bold red]¡Sacaste {primero}! Perdiste al toque. Pagás el case (${case}).[/]")
        return {"jugador": jugador, "resultado": "pierde", "cambio": -case, "detalle": f"sacó {primero} en primer tiro"}

    console.print(f"  ✅ [bold green]¡Sacaste {primero}![/] Tenés [bold]segundo tiro[/]. Presioná Enter para tirar...")

    segundo = lanzar_dado()
    console.print(f"  🎲 [bold]Segundo tiro:[/] {dado_emoji(segundo)} [bold]{segundo}[/]")

    if segundo > primero:
        console.print(f"  🎉 [bold green]¡{segundo} > {primero}! Ganaste la apuesta. Te llevás ${case}.[/]")
        return {"jugador": jugador, "resultado": "gana", "cambio": case, "detalle": f"{segundo} > {primero}"}
    else:
        console.print(f"  😞 [bold red]{segundo} no es mayor que {primero}. Perdiste lo apostado (${case}).[/]")
        return {"jugador": jugador, "resultado": "pierde", "cambio": -case, "detalle": f"{segundo} <= {primero}"}


def main(
    players: list = ["Jugador andres", "Jugadora yuri", "Jugador carlos", "Jugadora laura"],
    initial_money: int = 300,
    case: int = 100,
    seed: int = 0,
):
    if seed:
        random.seed(seed)

    mesa = 0
    dinero = {p: initial_money for p in players}
    historial = []
    turno = 0

    console.print(Panel.fit(
        "[bold yellow]🎲 G U A Y A B I T A 🎲[/]\n"
        "[italic]El juego del dado colombiano[/]",
        border_style="bright_yellow"
    ))

    console.print(f"[bold]Jugadores:[/] {', '.join(players)}")
    console.print(f"[bold]Saldo inicial:[/] ${initial_money}  |  [bold]Case:[/] ${case}\n")

    for p in players:
        if dinero[p] >= case:
            dinero[p] -= case
            mesa += case
            console.print(f"  [yellow]{p}[/] pone el case (${case}). [bold]Mesa:[/] ${mesa}")

    ronda_actual = 0
    while True:
        ronda_actual += 1
        jugador = players[turno % len(players)]

        mostrar_mesa(mesa, dinero, ronda_actual)

        if dinero[jugador] < case:
            console.print(f"  🚫 [bold red]{jugador} no tiene para el case. ¡Eliminado![/]")
            break

        resultado = ronda(jugador, case, ronda_actual)
        dinero[jugador] += resultado["cambio"]
        mesa -= resultado["cambio"]
        historial.append({**resultado, "ronda": ronda_actual})

        if mesa <= 0:
            console.print(Panel("[bold red]💸 ¡La mesa se quedó sin dinero![/]", border_style="red"))
            break

        activos = [p for p in players if dinero[p] >= case]
        if len(activos) <= 1:
            console.print(Panel("[bold yellow]⚠️ Solo queda un jugador con fondos. Juego terminado.[/]", border_style="yellow"))
            break

        turno += 1

    ganador = max(players, key=lambda p: dinero[p])
    saldo_final = dinero.copy()

    resumen = Table(title="🏆 Resultado Final", box=box.DOUBLE_EDGE, title_style="bold yellow")
    resumen.add_column("Jugador", style="bold")
    resumen.add_column("Saldo Final", justify="right")
    resumen.add_column("Estado", justify="center")
    for p in players:
        estado = "🏆 GANADOR" if p == ganador else ("❌ Eliminado" if dinero[p] < case else "")
        resumen.add_row(p, f"${dinero[p]}", estado)

    console.print(resumen)
    console.print(f"\n[bold yellow]🏆 Ganador:[/] [bold green]{ganador}[/] con ${dinero[ganador]}")

    return {
        "ganador": ganador,
        "saldo_final": saldo_final,
        "rondas_jugadas": ronda_actual,
        "historial": historial,
    }