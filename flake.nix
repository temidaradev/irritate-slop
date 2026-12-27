{
  description = "Desktop AI Inference Lab (Arc B580 Vulkan + Ryzen 7 7800X3D AVX-512)";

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

        # Allow -march=native through nixpkgs cc-wrapper so AVX-512 + VNNI + BF16 compile cleanly
        NIX_ENFORCE_NO_NATIVE = 0;

        shellHook = ''
          unset NIX_ENFORCE_NO_NATIVE
          export VK_LOADER_DRIVERS_DISABLE=""
          echo "[irritate-slop] Nix devShell ready (Vulkan + native AVX-512 enabled)"
        '';
      };
    };
}
