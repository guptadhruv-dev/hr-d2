from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import random
import socket
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ibot.analytics.report import Report
from ibot.app import Interviewer
from ibot.brain.client import Brain, make_clients
from ibot.brain.policy import LlmFollowUps, LlmReportWriter, LlmTailor
from ibot.config import REPO_ROOT, Config
from ibot.face.model import FaceModel
from ibot.messages import OperatorAction, OperatorCommand, Phase, PhaseChanged, ReportReady
from ibot.models import CandidateProfile
from ibot.services import RuleBasedFollowUps
from ibot.store import SessionStore

log = logging.getLogger(__name__)

KEY_ACTIONS = {
    "repeat": OperatorAction.REPEAT,
    "skip": OperatorAction.SKIP,
    "end": OperatorAction.END,
    "reset": OperatorAction.RESET,
}


class Busy(RuntimeError):
    pass


def safe_mode() -> bool:
    path = os.environ.get("HRD2_SAFE_MODE", "")
    return bool(path) and Path(path).exists()


@dataclass
class RobotStatus:
    phase: Phase = Phase.IDLE
    session_id: str = ""
    reports: dict[str, Report] = field(default_factory=dict)


class Robot:
    def __init__(
        self,
        config: Config,
        *,
        microphone: Any = None,
        default_settings: Mapping[str, Any] | None = None,
        default_profile: CandidateProfile | None = None,
    ) -> None:
        self.config = config
        self.status = RobotStatus()
        self.stopped = asyncio.Event()
        self._microphone = microphone
        self._default_settings = dict(default_settings or {})
        self._default_profile = default_profile or CandidateProfile()
        self._closers: list[Any] = []
        self._async_closers: list[Any] = []
        self._api_server: Any = None
        self._api_task: asyncio.Task[None] | None = None
        self._backends_task: asyncio.Task[None] | None = None
        self.face: FaceModel | None = None
        self.voice: Any = None
        self.mac_asr: Any = None
        self.mic: Any = None
        self.ears: Any = None
        self.safe = False

    async def start(self) -> None:
        cfg = self.config
        self.safe = safe_mode()
        if self.safe:
            log.warning(
                "safe mode: the last starts did not stay up for 3 minutes, "
                "so servos and camera are off for this run"
            )
        rng = random.Random()
        self.store = SessionStore(cfg.paths.data_dir)
        self.brain = Brain(make_clients(cfg.brain))
        self._async_closers.append(self.brain.aclose)
        rules = RuleBasedFollowUps(cfg.followups, rng)
        if cfg.robot.brain == "rules" or not self.brain.clients:
            policy, tailor, writer = rules, None, None
        else:
            policy = LlmFollowUps(
                self.brain,
                rules,
                rng,
                timeout_s=cfg.followups.timeout_s,
                reasoning_timeout_s=cfg.followups.reasoning_timeout_s,
            )
            tailor = LlmTailor(self.brain, timeout_s=cfg.brain.tailor_timeout_s)
            writer = LlmReportWriter(self.brain, timeout_s=cfg.brain.report_timeout_s)
        self.app = Interviewer(cfg, policy=policy, store=self.store, tailor=tailor, writer=writer)
        await self.app.start()
        bus = self.app.bus
        bus.subscribe(PhaseChanged, self._on_phase, name="robot-phase")
        bus.subscribe(ReportReady, self._on_report, name="robot-report")
        await self._start_voice()
        await self._start_ears()
        self._start_face()
        self._start_vision()
        self._start_body()
        if cfg.robot.api_enabled:
            await self._start_api()
        self._backends_task = asyncio.get_running_loop().create_task(
            self._report_backends(), name="backends"
        )

    async def _start_voice(self) -> None:
        bus = self.app.bus
        if self.config.robot.voice == "console":
            from ibot.sim.console import ConsoleVoice

            ConsoleVoice(bus)
            return
        from ibot.speech.audio import Speaker
        from ibot.speech.voice import KokoroSynth, MacSynth, Voice

        speech = self.config.speech
        synth = None
        if speech.tts_model.exists() and speech.tts_voices.exists():
            synth = await asyncio.to_thread(KokoroSynth, speech)
        else:
            log.warning("no Kokoro at %s; the voice needs the Mac", speech.tts_model)
        mac = MacSynth(speech) if speech.mac_voice_enabled else None
        if synth is None and mac is None:
            from ibot.sim.console import ConsoleVoice

            log.error("no voice: Kokoro is not installed and the Mac voice is off; printing lines")
            ConsoleVoice(bus)
            return
        speaker = Speaker(speech.output_device)
        self.voice = Voice(bus, speech, speaker, synth, mac)
        self._async_closers.append(self.voice.close)
        self._closers.append(speaker.close)

    async def _start_ears(self) -> None:
        bus = self.app.bus
        if self.config.robot.ears == "console":
            from ibot.sim.console import ConsoleEars

            ConsoleEars(bus)
            return
        from ibot.speech.asr import AccurateTranscriber, LocalParakeet, MacTranscriber
        from ibot.speech.audio import Microphone
        from ibot.speech.ears import MicEars

        asr = self.config.asr
        speech = self.config.speech
        if asr.mac_enabled:
            self.mac_asr = MacTranscriber(asr.mac_url, asr.mac_timeout_s)
            self._async_closers.append(self.mac_asr.aclose)
        local = None
        if asr.local_model_dir.exists():
            local = LocalParakeet(asr.local_model_dir, asr.local_threads)
            if self.mac_asr is None:
                threading.Thread(target=local.warm, name="parakeet-warm", daemon=True).start()
        else:
            log.warning("no local Parakeet at %s; transcripts need the Mac", asr.local_model_dir)
        mic = self._microphone
        if mic is None:
            import sounddevice

            try:
                mic = Microphone(speech.input_device, speech.input_gain_db)
                mic.start()
            except (sounddevice.PortAudioError, OSError, ValueError) as e:
                log.warning("robot microphone unavailable (%s); phone audio is still available", e)
                if mic is not None:
                    with contextlib.suppress(sounddevice.PortAudioError):
                        mic.stop()
                mic = None
        self.mic = mic
        if mic is not None:
            self._closers.append(mic.stop)
        self.ears = MicEars(
            bus, speech, mic, AccurateTranscriber(self.mac_asr, local, asr.mac_wait_s)
        )
        if self._microphone is not None:
            self._microphone.start()

    def _start_face(self) -> None:
        level = (lambda: self.voice.level) if self.voice is not None else (lambda: 0.0)
        self.face = FaceModel(self.app.bus, level=level, links=self._links())
        for client in self.brain.clients:
            if client.name == "mac":
                client.on_result = self.face.set_mac_brain

    def _start_vision(self) -> None:
        if not self.config.vision.enabled or self.safe:
            return
        from ibot.vision.watcher import Watcher

        watcher = Watcher(
            self.app.bus, self.config.vision, self.config.paths.data_dir / "vision-running"
        )
        if watcher.start():
            self._closers.append(watcher.close)

    def _start_body(self) -> None:
        from ibot.body.body import make_body

        kind = (
            "sim" if self.safe and self.config.robot.body == "pca9685" else self.config.robot.body
        )
        body = make_body(self.app.bus, kind, self.config.body)
        if body is not None:
            self._closers.append(body.close)

    async def _start_api(self) -> None:
        import uvicorn

        from ibot.api.server import create_api

        r = self.config.robot
        server = uvicorn.Server(
            uvicorn.Config(
                create_api(self),
                host=r.api_host,
                port=r.api_port,
                log_config=None,
                access_log=False,
                lifespan="off",
                ssl_certfile=str(REPO_ROOT / r.api_tls_cert) if r.api_tls_cert else None,
                ssl_keyfile=str(REPO_ROOT / r.api_tls_key) if r.api_tls_key else None,
                ws_max_size=32768,
            )
        )
        task = asyncio.get_running_loop().create_task(server.serve(), name="api")
        for _ in range(100):
            if server.started or task.done():
                break
            await asyncio.sleep(0.05)
        if not server.started:
            server.should_exit = True
            await asyncio.wait({task}, timeout=2)
            error = task.exception() if task.done() and not task.cancelled() else None
            log.error("API did not start on port %d (%r); running without it", r.api_port, error)
            return
        self._api_server = server
        self._api_task = task
        log.info("API listening on %s:%d", r.api_host, r.api_port)

    def site_url(self) -> str:
        r = self.config.robot
        if r.site_url:
            return r.site_url
        host = socket.gethostname()
        if not host.endswith(".local"):
            host = f"{host.split('.')[0]}.local"
        scheme = "https" if r.api_tls_cert else "http"
        return f"{scheme}://{host}:{r.api_port}"

    def _links(self) -> tuple[tuple[str, str], ...]:
        r = self.config.robot
        links = []
        if r.wifi_ssid and r.wifi_password:
            links.append(
                (
                    f"Join Wi-Fi {r.wifi_ssid}",
                    f"WIFI:T:WPA;S:{_qr_escape(r.wifi_ssid)};P:{_qr_escape(r.wifi_password)};;",
                )
            )
        url = self.site_url()
        links.append((f"Then open {url}" if links else f"Open {url}", url))
        return tuple(links)

    async def _report_backends(self) -> None:
        last = ""
        while not self.stopped.is_set():
            parts = []
            mac_brain = False
            for client in self.brain.clients:
                up = await client.available()
                if client.name == "mac" and up and client.talking is not True:
                    up = await client.verify()
                mac_brain = mac_brain or (client.name == "mac" and up and bool(client.talking))
                parts.append(f"{client.name} {'on' if up else 'off'}")
            if self.mac_asr is not None:
                parts.append(f"ears {'on' if await self.mac_asr.available() else 'off'}")
            if getattr(self.mic, "last_peak", None) == 0.0:
                parts.append("MIC SILENT")
                log.error("the microphone delivers pure silence (no permission or wrong device)")
            status = " · ".join(parts)
            if status != last:
                log.info("backends: %s", status)
                last = status
            if self.face is not None:
                self.face.set_mac_brain(mac_brain)
            if self.status.phase not in (Phase.IDLE, Phase.DONE):
                for client in self.brain.clients:
                    await client.keep_warm()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.stopped.wait(), 10)

    def _on_phase(self, msg: PhaseChanged) -> None:
        self.status.phase = msg.new
        if msg.new is Phase.IDLE:
            self.status.session_id = ""

    def _on_report(self, msg: ReportReady) -> None:
        self.status.reports[msg.session_id] = msg.report
        while len(self.status.reports) > 20:
            self.status.reports.pop(next(iter(self.status.reports)))

    def start_session(
        self,
        settings: Mapping[str, Any] | None = None,
        profile: CandidateProfile | None = None,
    ) -> str:
        if self.status.phase not in (Phase.IDLE, Phase.DONE):
            raise Busy(f"an interview is in progress ({self.status.phase})")
        merged = {**self._default_settings, **(settings or {})}
        session_id = self.app.request_session(
            settings=merged, profile=profile or self._default_profile
        )
        self.status.session_id = session_id
        self.status.phase = Phase.PREPARING
        if self.face is not None:
            self.face.set_session(session_id)
        log.info("session %s requested", session_id)
        return session_id

    def operator(self, action: OperatorAction) -> None:
        self.app.bus.publish(OperatorCommand(action))

    def key(self, name: str) -> None:
        phase = self.status.phase
        if name == "quit":
            self.stopped.set()
        elif name == "start" and phase in (Phase.IDLE, Phase.DONE):
            self.start_session()
        elif name == "pause":
            self.operator(OperatorAction.RESUME if phase is Phase.PAUSED else OperatorAction.PAUSE)
        elif name in KEY_ACTIONS:
            self.operator(KEY_ACTIONS[name])

    async def close(self) -> None:
        if self.ears is not None:
            self.ears.close()
        if self._api_server is not None:
            self._api_server.should_exit = True
            if self._api_task is not None:
                await asyncio.wait({self._api_task}, timeout=3)
        self.stopped.set()
        for closer in reversed(self._async_closers):
            try:
                await closer()
            except Exception:
                log.exception("closing failed")
        for closer in reversed(self._closers):
            try:
                await asyncio.to_thread(closer)
            except Exception:
                log.exception("closing failed")
        if hasattr(self, "app"):
            await self.app.stop()


def _qr_escape(text: str) -> str:
    return "".join("\\" + c if c in '\\;,:"' else c for c in text)
