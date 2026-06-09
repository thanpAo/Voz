from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_enroll(args) -> int:
    from core.auth_system import AuthSystem
    system = AuthSystem()
    files = args.files if hasattr(args, "files") and args.files else None
    try:
        system.enroll_user(args.user, audio_files=files)
        return 0
    except Exception as e:
        print(f"\n  Error en enrollamiento: {e}")
        return 1


def cmd_auth(args) -> int:
    from core.auth_system import AuthSystem
    system = AuthSystem()
    audio_file = args.file if hasattr(args, "file") and args.file else None
    result = system.authenticate(args.user, audio_file=audio_file)
    return 0 if result.success else 1


def cmd_delete(args) -> int:
    from core.auth_system import AuthSystem
    system = AuthSystem()
    ok = system.delete_user(args.user)
    if ok:
        print(f"  Usuario '{args.user}' eliminado.")
    else:
        print(f"  Usuario '{args.user}' no encontrado.")
    return 0 if ok else 1


def cmd_list(args) -> int:
    from core.auth_system import AuthSystem
    system = AuthSystem()
    users = system.list_users()
    if not users:
        print("  (No hay usuarios enrollados)")
    else:
        print(f"\n  Usuarios registrados ({len(users)}):")
        for u in users:
            print(f"    • {u}")
    return 0


def cmd_info(args) -> int:
    from core.auth_system import AuthSystem
    system = AuthSystem()
    info = system.user_info(args.user)
    if info is None:
        print(f"  Usuario '{args.user}' no encontrado.")
        return 1
    print(f"\n  Info de '{args.user}':")
    for k, v in info.items():
        print(f"    {k:25s}: {v}")
    return 0


def cmd_test(args) -> int:
    from tests.test_system import run_all_tests
    success = run_all_tests()
    return 0 if success else 1


def cmd_demo(args) -> int:
    #Demo completo sin hardware de micrófono (usa audio sintético)
    import time
    import numpy as np
    import scipy.signal as sc_signal
    from pathlib import Path
    from config import SAMPLE_RATE, TEMP_DIR
    from utils.audio_utils import preprocess_audio, save_audio
    from core.auth_system import AuthSystem

    print("\n" + "═" * 60)
    print("  DEMO — Sistema de Autenticación Biométrica de Voz")
    print("  (Audio sintético — no se requiere micrófono)")
    print("═" * 60)

    def synth_speech(duration=3.0, seed=0):
        rng = np.random.default_rng(seed)
        n = int(SAMPLE_RATE * duration)
        t = np.linspace(0, duration, n, endpoint=False)
        f0 = 130 + rng.uniform(-10, 10)
        jitter = rng.normal(0, 1.5, n)
        f0t = f0 + np.cumsum(jitter) * 0.001
        g = sum((1/h) * np.sin(2*np.pi*h*f0t*t + rng.uniform(0, 2*np.pi))
                for h in range(1, 12))
        noise = rng.standard_normal(n) * 0.06
        sos1 = sc_signal.butter(2, [700,900],   btype="band", fs=SAMPLE_RATE, output="sos")
        sos2 = sc_signal.butter(2, [1100,1400], btype="band", fs=SAMPLE_RATE, output="sos")
        audio = sc_signal.sosfilt(sos1, g)*0.6 + sc_signal.sosfilt(sos2, g)*0.4 + noise
        audio = audio.astype(np.float32)
        peak = np.max(np.abs(audio))
        return audio / peak * 0.8 if peak > 1e-6 else audio

    def replay_sim(audio):
        sos = sc_signal.butter(4, 4000, btype="low", fs=SAMPLE_RATE, output="sos")
        a = sc_signal.sosfilt(sos, audio).astype(np.float32)
        a = np.round(a * 128) / 128
        a += np.random.randn(len(a)).astype(np.float32) * 0.004
        peak = np.max(np.abs(a))
        return a / peak * 0.7 if peak > 1e-6 else a

    system = AuthSystem()
    uid = f"demo_alice_{int(time.time())}"
    temp = Path(TEMP_DIR)
    temp.mkdir(parents=True, exist_ok=True)

    #  1. Enrollamiento 
    print("\n PASO 1: Enrollando usuario 'Alice'…")
    sample_paths = []
    for i in range(3):
        audio = preprocess_audio(synth_speech(5.0, seed=i))
        p = temp / f"{uid}_enroll_{i}.wav"
        save_audio(audio, p)
        sample_paths.append(str(p))

    system.enroll_user(uid, audio_files=sample_paths)

    #  2. Autenticación legítima 
    print("\nPASO 2: Intento legítimo de 'Alice'…")
    live_audio = preprocess_audio(synth_speech(3.0, seed=50))
    live_path  = temp / f"{uid}_live.wav"
    save_audio(live_audio, live_path)
    r1 = system.authenticate(uid, audio_file=str(live_path))

    #  3. Ataque de replay 
    print("\nPASO 3: Ataque de replay (grabación de Alice)…")
    replay_audio = preprocess_audio(replay_sim(synth_speech(3.0, seed=50)))
    replay_path  = temp / f"{uid}_replay.wav"
    save_audio(replay_audio, replay_path)
    r2 = system.authenticate(uid, audio_file=str(replay_path))

    #  4. Intruso (otro locutor) 
    print("\n PASO 4: Intento de intruso (Bob)…")
    bob_n = int(SAMPLE_RATE * 3.0)
    t_b   = np.linspace(0, 3.0, bob_n, endpoint=False)
    bob_f0 = 220.0
    bob_g  = sum((1/h)*np.sin(2*np.pi*h*bob_f0*t_b) for h in range(1,8))
    sos_b  = sc_signal.butter(2, [1500,2500], btype="band", fs=SAMPLE_RATE, output="sos")
    bob_audio = preprocess_audio(sc_signal.sosfilt(sos_b, bob_g).astype(np.float32))
    bob_path  = temp / f"{uid}_bob.wav"
    save_audio(bob_audio, bob_path)
    r3 = system.authenticate(uid, audio_file=str(bob_path))

    #  5. Resumen 
    print("\n" + "═" * 60)
    print("  RESUMEN DEL DEMO")
    print("═" * 60)
    results = [
        ("Alice (legítima)",       r1),
        ("Replay de Alice",        r2),
        ("Bob (impostor)",         r3),
    ]
    for label, r in results:
        icon = "bien" if r.success else "no"
        stage = f"[{r.stage_failed}]" if r.stage_failed else ""
        lscore = f"live={r.liveness.liveness_score:.2f}" if r.liveness else ""
        vsim   = (f"sim={r.verification.similarity:.2f}"
                  if r.verification else "")
        print(f"  {icon}  {label:<25} {stage:<12} {lscore}  {vsim}")
    print("═" * 60 + "\n")

    # Limpieza
    system.delete_user(uid)
    for p in sample_paths + [str(live_path), str(replay_path), str(bob_path)]:
        Path(p).unlink(missing_ok=True)

    return 0


# Argparse

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="voice_auth",
        description="Sistema de Autenticación Biométrica de Voz con Anti-Spoofing",
    )
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Activar logging detallado")
    sub = p.add_subparsers(dest="command", required=True)

    # enroll
    e = sub.add_parser("enroll", help="Enrollar usuario")
    e.add_argument("user", help="ID del usuario")
    e.add_argument("--files", nargs="+", metavar="WAV",
                   help="Archivos WAV de muestra (opcional; si no se usa micrófono)")

    # auth
    a = sub.add_parser("auth", help="Autenticar usuario")
    a.add_argument("user", help="ID del usuario")
    a.add_argument("--file", metavar="WAV",
                   help="Archivo WAV de prueba (opcional)")

    # delete
    d = sub.add_parser("delete", help="Eliminar usuario")
    d.add_argument("user", help="ID del usuario")

    # list
    sub.add_parser("list", help="Listar usuarios enrollados")

    # info
    i = sub.add_parser("info", help="Información de un usuario")
    i.add_argument("user", help="ID del usuario")

    # test
    sub.add_parser("test", help="Ejecutar suite de pruebas")

    # demo
    sub.add_parser("demo", help="Demo completo con audio sintético")

    return p


def main() -> int:
    parser = build_parser()
    args   = parser.parse_args()
    setup_logging(args.verbose)

    dispatch = {
        "enroll": cmd_enroll,
        "auth":   cmd_auth,
        "delete": cmd_delete,
        "list":   cmd_list,
        "info":   cmd_info,
        "test":   cmd_test,
        "demo":   cmd_demo,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
