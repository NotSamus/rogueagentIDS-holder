"""
The capture of engine.py with Ollama as the inference server, for experiments run with the
Ollama provider. Everything else is the engine's: a fresh server container per prompt, the
tcpdump sidecar sharing its network, a client on the isolated network, the same files.

  - The server is the ollama/ollama image with OLLAMA_DIR mounted, listening on its container's
    loopback only. A TLS proxy in the same network namespace (toolbox/tls_proxy.py, as in the
    multi-agent experiments) listens on the port the app's own server uses, so the capture holds
    only TLS and the analysis finds the response stream the same way.
  - The client (toolbox/client_ollama.py) loads the model, then streams /api/generate. It
    needs nothing but Python, so no image is built: it runs in the plain Python image.
  - The model is one downloaded in Settings (settings/ollama_models.py).

A Custom Experiment can mix the providers: its Hugging Face scenarios run as in engine.py,
in the same run, so the image of the app's own server is built too.
"""

from __future__ import annotations

import time

from storage import OLLAMA_DIR

from . import docker_cli as docker
from . import engine
from .base import Variant
from .engine import CERTS_MOUNT, DOCKERFILE, INFERENCE_PORT, NETSHOOT_IMAGE, TOOLBOX_DIR, Experiment

# Kept on the host after the run: it is several GB, and every run on Ollama needs it.
OLLAMA_IMAGE  = "ollama/ollama"
CLIENT_SCRIPT = TOOLBOX_DIR / "client_ollama.py"
PROXY_SCRIPT  = TOOLBOX_DIR / "tls_proxy.py"
OLLAMA_PORT   = 11434   # on the server container's loopback; the proxy is the only way in


def ensure_ollama_image(run: Experiment) -> None:
    if not docker.exists("image", OLLAMA_IMAGE):
        run.log(f"[setup] Pulling {OLLAMA_IMAGE} (kept for later runs)...")
        docker.must("pull", OLLAMA_IMAGE, ctx=f"docker pull {OLLAMA_IMAGE}")


class OllamaExperiment(Experiment):
    def _setup(self) -> None:
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self._client_image = docker.base_image(DOCKERFILE)   # the Python image the toolbox is built on
        with engine._lock:
            new = [img for img in (self._client_image, NETSHOOT_IMAGE) if not docker.exists("image", img)]
            engine._set_pulled_images(engine._pulled_images() + new)

        self._set_step("Pulling the Ollama, client and tcpdump images")
        ensure_ollama_image(self)
        docker.must("pull", self._client_image, ctx=f"docker pull {self._client_image}")
        docker.run("pull", NETSHOOT_IMAGE)
        if any(v.provider != "ollama" for v in self.variants):
            self._build_image()
        self._make_cert()
        self.log("[setup] ✓ Images ready.")

        self._set_step("Preparing network" + ("s" if len(self._workers) > 1 else ""))
        for w in self._workers:
            docker.must(
                "network", "create", "--driver", "bridge", "--internal",
                "--label", self.label, w["network"],
                ctx=f"create network {w['network']}",
            )
            self.log(f"[setup] ✓ Created isolated network: {w['network']}")

    def _start_inference(self, k: int, variant: Variant) -> str:
        if variant.provider != "ollama":
            return super()._start_inference(k, variant)
        cname = f"mallm-{self.id}-w{k + 1}-llm"
        docker.rm_container(cname)
        docker.must(
            "run", "-d", "--name", cname, "--label", self.label,
            # The client addresses the server by this name, which the proxy passes on as it is.
            # Listening on loopback, Ollama refuses (403) host names other than localhost or its own.
            "--hostname", cname,
            "--network", self._workers[k]["network"],
            *engine._gpu_args(self._workers[k]["gpus"]),
            "-v", f"{OLLAMA_DIR}:/root/.ollama",
            "-e", f"OLLAMA_HOST=127.0.0.1:{OLLAMA_PORT}",
            OLLAMA_IMAGE,
            ctx="start Ollama",
        )
        tls = f"mallm-{self.id}-w{k + 1}-tls"
        docker.rm_container(tls)   # the previous prompt's, whose server is gone
        docker.must(
            "run", "-d", "--name", tls, "--label", self.label,
            "--network", f"container:{cname}",
            "-v", f"{PROXY_SCRIPT}:/tls_proxy.py:ro",
            "-v", f"{self.certs_dir}:{CERTS_MOUNT}:ro",
            self._client_image, "python", "/tls_proxy.py",
            "--listen-port", str(INFERENCE_PORT),
            "--upstream-port", str(OLLAMA_PORT),
            "--cert", f"{CERTS_MOUNT}/cert.pem", "--key", f"{CERTS_MOUNT}/key.pem",
            ctx="start TLS proxy",
        )
        time.sleep(1)
        if not docker.run("ps", "-q", "--filter", f"name=^{tls}$").stdout.strip():
            logs = docker.run("logs", tls)
            raise engine.FatalRunError(f"The TLS proxy stopped: {(logs.stderr or logs.stdout).strip()[-500:]}")
        self.log(f"[inference] ✓ Container started: {cname} (Ollama, TLS proxy on port {INFERENCE_PORT})")
        return cname

    def _client_command(self, variant: Variant) -> list[str]:
        if variant.provider != "ollama":
            return super()._client_command(variant)
        sampling = [] if variant.temperature is None else ["--temperature", str(variant.temperature)]
        return [
            "-v", f"{CLIENT_SCRIPT}:/client_ollama.py:ro",
            self._client_image, "python", "/client_ollama.py",
            "--model", variant.model,
            *sampling,
        ]
