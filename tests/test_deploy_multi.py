"""Step 11: static checks of the multi-instance deployment files (no Docker needed).

These validate the configuration, not a running stack: the images could not be pulled in the
environment this was written in, so the compose stack itself is verified by `docker compose
config` (CI) and by the manual checklist in the README."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "docker-compose.multi.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]


def test_redis_is_never_published_and_sits_on_an_internal_network_only():
    redis = SERVICES["redis"]
    assert "ports" not in redis and "expose" not in redis
    assert redis["networks"] == ["data"]
    assert COMPOSE["networks"]["data"]["internal"] is True


def test_only_the_load_balancer_publishes_a_port_and_only_on_loopback():
    for name, service in SERVICES.items():
        ports = service.get("ports", [])
        if name == "loadbalancer":
            assert ports and all(str(p).startswith("127.0.0.1:") for p in ports)
        else:
            assert not ports, name


@pytest.mark.parametrize("name", ["redis", "guardforge", "loadbalancer"])
def test_every_service_is_hardened(name):
    service = SERVICES[name]
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in service["security_opt"]
    assert service.get("privileged") is not True


@pytest.mark.parametrize("name", ["redis", "loadbalancer"])
def test_third_party_images_are_pinned_to_an_exact_version(name):
    image = SERVICES[name]["image"]
    assert ":" in image and not image.endswith(":latest")
    assert re.search(r":\d+\.\d+\.\d+", image), image


def test_redis_has_a_healthcheck_persistence_and_fails_closed_when_full():
    redis = SERVICES["redis"]
    assert redis["healthcheck"]["test"]
    command = " ".join(map(str, redis["command"]))
    assert "--appendonly yes" in command.replace('"', "")
    assert "noeviction" in command
    assert any(str(v).startswith("redis-data:/data") for v in redis["volumes"])
    assert SERVICES["guardforge"]["depends_on"]["redis"]["condition"] == "service_healthy"


def test_no_secret_has_a_default_value_in_the_compose_file():
    text = (ROOT / "docker-compose.multi.yml").read_text(encoding="utf-8")
    for name in ("REDIS_PASSWORD", "LOG_HASH_SALT"):
        uses = re.findall(r"\$\{" + name + r"([^}]*)\}", text)
        assert uses and all(u.startswith(":?") for u in uses), name  # required, never defaulted


def test_application_replicas_use_the_shared_backend_in_production_mode():
    app = SERVICES["guardforge"]
    env = app["environment"]
    assert env["APP_ENV"] == "production" and env["LIMITS_BACKEND"] == "redis"
    assert env["REDIS_URL"].startswith("redis://guardforge:") and "@redis:6379" in env["REDIS_URL"]
    assert app["deploy"]["replicas"] >= 2
    assert "container_name" not in app           # would forbid scaling
    assert "/ready" in " ".join(app["healthcheck"]["test"])
    assert env["FORWARDED_ALLOW_IPS"] != "*"


def test_forwarded_headers_are_trusted_only_from_the_load_balancer():
    lb_ip = SERVICES["loadbalancer"]["networks"]["edge"]["ipv4_address"]
    assert SERVICES["guardforge"]["environment"]["FORWARDED_ALLOW_IPS"] == lb_ip
    nginx = (ROOT / "deploy/nginx/nginx.conf").read_text(encoding="utf-8")
    assert "proxy_set_header X-Forwarded-For $remote_addr;" in nginx      # overwrite, not append
    assert "$proxy_add_x_forwarded_for" not in nginx
    assert "proxy_next_upstream error timeout" in nginx and "tries 1" in nginx


def test_the_hardened_single_instance_files_are_untouched_in_spirit():
    single = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["guardforge"]
    assert single["read_only"] is True and single["cap_drop"] == ["ALL"]
    assert single["ports"] == ["127.0.0.1:8000:8000"]
    assert "redis" not in (ROOT / "Dockerfile").read_text(encoding="utf-8").lower()


def test_redis_acl_script_disables_default_user_and_grants_no_admin_commands():
    script = (ROOT / "deploy/redis/start.sh").read_text(encoding="utf-8")
    assert "--user default off" in script
    for forbidden in ("+@all", "+flushall", "+flushdb", "+config", "+keys", "+shutdown", "+debug", "+acl"):
        assert forbidden not in script
    assert "-@all" in script and "~${prefix}:*" in script


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker CLI not installed")
def test_compose_file_is_valid(monkeypatch):
    env = {"REDIS_PASSWORD": "x" * 32, "LOG_HASH_SALT": "y" * 32, "PATH": "/usr/bin:/bin:/usr/local/bin"}
    result = subprocess.run(
        ["docker", "compose", "-f", str(ROOT / "docker-compose.multi.yml"), "config", "-q"],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    missing = subprocess.run(
        ["docker", "compose", "-f", str(ROOT / "docker-compose.multi.yml"), "config", "-q"],
        env={"PATH": env["PATH"]}, capture_output=True, text=True,
    )
    assert missing.returncode != 0  # refuses to start without the required secrets
