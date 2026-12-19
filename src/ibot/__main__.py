from __future__ import annotations

import argparse
import asyncio
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any

from ibot.app import Interviewer
from ibot.config import Config, ConfigError, load_config
from ibot.engine.lines import all_lines
from ibot.models import CandidateProfile
from ibot.sim.console import HELP, ConsoleEars, ConsoleVoice, format_report
from ibot.store import SessionStore

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(name)s: %(message)s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ibot", description="Mock-interview robot")
    parser.add_argument("-v", "--verbose", action="store_true", help="log bus traffic")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("sim", help="interview in the terminal")
    sim.add_argument("--questions", type=int, help="number of main questions")
    sim.add_argument("--focus", choices=["behavioural", "motivation", "resume", "mixed"])
    sim.add_argument("--tone", choices=["warm", "neutral", "formal"])
    sim.add_argument("--strictness", choices=["gentle", "balanced", "tough"])
    sim.add_argument("--followups", type=int, help="follow-ups allowed per question (0 = off)")
    sim.add_argument("--role", help='target role, e.g. "data analyst intern"')
    sim.add_argument("--no-warmup", action="store_true")
    sim.add_argument("--no-candidate-questions", action="store_true")
    sim.add_argument("--seed", type=int, help="fix question choice and line variants")
    sim.add_argument("--no-save", action="store_true", help="don't write data/sessions/")

    sub.add_parser("lines", help="print all fixed lines")

    run = sub.add_parser("run", help="run the robot: voice, ears, face, body, API")
    run.add_argument(
        "--mac-local",
        action="store_true",
        help="use the Mac helpers on 127.0.0.1",
    )
    run.add_argument("--windowed", action="store_true", help="face in a window, not fullscreen")
    run.add_argument("--console", action="store_true", help="type answers, print the robot's lines")
    run.add_argument("--no-face", action="store_true")
    run.add_argument("--no-api", action="store_true")
    run.add_argument("--rules", action="store_true", help="no LLM; rule-based follow-ups")
    run.add_argument("--body", choices=["pca9685", "sim", "none"])
    run.add_argument("--auto-start", action="store_true", help="start an interview at once")
    run.add_argument("--questions", type=int)
    run.add_argument("--followups", type=int)
    run.add_argument("--role")
    run.add_argument("--strictness", choices=["gentle", "balanced", "tough"])
    run.add_argument(
        "--reasoning", action="store_true", default=None, help="the LLM thinks before replying"
    )
    run.add_argument("--resume", type=Path, help="plain-text résumé for the auto-started session")

    args = parser.parse_args(argv)
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if args.verbose else logging.WARNING)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format=LOG_FORMAT,
        datefmt="%H:%M:%S",
        handlers=[console],
    )
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.command == "lines":
        for line in all_lines():
            print(f"{line.id:<28} {line.text}")
        return 0

    if args.command == "run":
        return _run(args)

    try:
        config = load_config()
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    settings: dict[str, Any] = {
        k: v
        for k, v in {
            "question_count": args.questions,
            "focus": args.focus,
            "tone": args.tone,
            "followups_per_question": args.followups,
            "role": args.role,
            "strictness": args.strictness,
        }.items()
        if v is not None
    }
    if args.no_warmup:
        settings["warmup"] = False
    if args.no_candidate_questions:
        settings["candidate_questions"] = False
    store = None if args.no_save else SessionStore(config.paths.data_dir)
    try:
        return asyncio.run(_sim(config, settings, store, args.seed))
    except KeyboardInterrupt:
        return 130


async def _sim(
    config: Config, settings: dict[str, Any], store: SessionStore | None, seed: int | None
) -> int:
    app = Interviewer(config, store=store, seed=seed)
    try:
        await app.start()
    except ConfigError as e:
        print(f"settings error: {e}", file=sys.stderr)
        return 2
    ConsoleVoice(app.bus)
    ConsoleEars(app.bus)
    print(HELP)
    try:
        report = await app.run_session(settings=settings, profile=CandidateProfile())
    except ConfigError as e:
        print(f"settings error: {e}", file=sys.stderr)
        return 2
    finally:
        await app.stop()
    if report is None:
        print("\n  (session reset)")
        return 0
    print(format_report(report))
    return 0


def _run(args: argparse.Namespace) -> int:
    from ibot.runner import run_robot

    robot: dict[str, Any] = {}
    overrides: dict[str, Any] = {"robot": robot}
    if args.mac_local:
        overrides["brain"] = {"mac_url": "http://127.0.0.1:11435/v1"}
        overrides["asr"] = {"mac_url": "http://127.0.0.1:8090"}
        overrides["speech"] = {"mac_voice_url": "http://127.0.0.1:8091"}
    if args.windowed:
        robot["fullscreen"] = False
    if args.console:
        robot.update(voice="console", ears="console", face="none")
    if args.no_face:
        robot["face"] = "none"
    if args.no_api:
        robot["api_enabled"] = False
    if args.rules:
        robot["brain"] = "rules"
    if args.body:
        robot["body"] = args.body
    try:
        config = load_config(overrides=overrides)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    _log_to_file(config.paths.data_dir / "logs" / "hrd2.log")
    settings = {
        k: v
        for k, v in {
            "question_count": args.questions,
            "followups_per_question": args.followups,
            "role": args.role,
            "reasoning": args.reasoning,
            "strictness": args.strictness,
        }.items()
        if v is not None
    }
    resume = args.resume.read_text(encoding="utf-8") if args.resume else ""
    return run_robot(
        config,
        auto_start=args.auto_start,
        settings=settings,
        profile=CandidateProfile(resume_text=resume),
    )


def _log_to_file(path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
    except OSError as e:
        logging.getLogger(__name__).warning("no log file at %s: %s", path, e)
        return
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, "%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(handler)


if __name__ == "__main__":
    sys.exit(main())
