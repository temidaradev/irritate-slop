{
  description = "Multi-Machine AI Inference Lab (Arc B580 Desktop + Arc 140T 64 GB ThinkPad)";

  inputs = {
    nixpkgs.url = "nixpkgs";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          cmake
          ninja
          pkg-config
          git
          shaderc          # provides glslc for ggml-vulkan SPIR-V shaders
          vulkan-headers
          vulkan-loader
          vulkan-tools
          curl
          openssl
          (python3.withPackages (ps: with ps; [
            numpy
            jinja2
            regex
            pyyaml
            tqdm
            requests
            pillow
            psutil
            zstandard
          ]))
          jq
        ];

        # Allow -march=native through nixpkgs cc-wrapper (AVX-512 on 7800X3D, AVX2+AVX_VNNI on Core Ultra 7 255H)
        NIX_ENFORCE_NO_NATIVE = 0;

        shellHook = ''
          unset NIX_ENFORCE_NO_NATIVE
          export VK_LOADER_DRIVERS_DISABLE=""
          echo "[irritate-slop] Nix devShell ready (Vulkan + native CPU ISA enabled)"
        '';
      };
    };
}
