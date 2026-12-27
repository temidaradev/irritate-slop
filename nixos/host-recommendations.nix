# Declarative NixOS configuration snippet (DO NOT apply automatically — review and merge
# into your NixOS flake or /etc/nixos/configuration.nix as desired).
{ config, pkgs, ... }:

{
  # 1. Open LAN port 8080 for llama-server (OpenAI API + Prometheus /metrics).
  #    Uncomment 50052 ONLY when using scripts/rpc-server.sh on a trusted LAN.
  networking.firewall.allowedTCPPorts = [
    8080
    # 50052 # ggml-rpc-server (no auth; prefer restricting to trusted LAN subnet)
  ];

  # 2. Group hygiene: ensures headless/systemd GPU access even if udev defaults tighten
  #    (currently /dev/dri/renderD128 is 0666 and card0 uses seat ACLs).
  users.users.temidaradev.extraGroups = [
    "render"
    "video"
  ];

  # 3. Optional: raise Intel `xe` compute engine preemption timeout from stock 640 ms to 10 s
  #    so heavy SYCL / Battlemage prefill kernels do not trigger GuC `ccs` resets under load.
  # systemd.tmpfiles.rules = [
  #   "w /sys/class/drm/card0/device/tile0/gt0/engines/ccs/preempt_timeout_us - - - - 10000000"
  # ];

  # 4. Optional: install the systemd user unit declaratively instead of symlinking manually.
  # systemd.user.services.llama-server = {
  #   description = "llama.cpp LAN Sidekick Server (Arc B580 Vulkan)";
  #   wantedBy = [ "default.target" ];
  #   after = [ "network-online.target" ];
  #   serviceConfig = {
  #     Type = "simple";
  #     WorkingDirectory = "/home/temidaradev/Projects/irritate-slop";
  #     ExecStart = "/home/temidaradev/Projects/irritate-slop/scripts/serve.sh qwen35-9b";
  #     Restart = "on-failure";
  #     RestartSec = 5;
  #   };
  #   environment = {
  #     HOST = "0.0.0.0";
  #     PORT = "8080";
  #     THREADS = "8";
  #     CTX = "32768";
  #     KV_TYPE = "q8_0";
  #   };
  # };
}
