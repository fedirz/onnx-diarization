{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };
  outputs =
    {
      nixpkgs,
      flake-utils,
      ...
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        linuxOnlyPkgs =
          with pkgs;
          if system == "x86_64-linux" then
            [
              # The 4 cuda packages below are needed for `onnxruntime-gpu`
              cudaPackages_12.libcurand
              cudaPackages_12.libcufft
              cudaPackages_12.cuda_cudart
              cudaPackages_12.cuda_nvrtc
            ]
          else
            [ ];

        linuxLibPath =
          if system == "x86_64-linux" then
            "/run/opengl-driver/lib:${
              pkgs.lib.makeLibraryPath [
                pkgs.cudaPackages_12.libcurand
                pkgs.cudaPackages_12.libcufft
                pkgs.cudaPackages_12.cuda_cudart
                pkgs.cudaPackages_12.cuda_nvrtc

                # Needed for `soundfile`
                pkgs.portaudio

                pkgs.zlib
                pkgs.stdenv.cc.cc
                pkgs.openssl
                pkgs.ffmpeg-full
              ]
            }"
          else
            "";
      in
      {
        devShells.default = pkgs.mkShell {
          nativeBuildInputs =
            with pkgs;
            [
              ffmpeg-full
              python313
              uv
              mutagen
              claude-code
            ]
            ++ linuxOnlyPkgs;

          DYLD_FALLBACK_LIBRARY_PATH = "${pkgs.lib.makeLibraryPath [ pkgs.ffmpeg-full ]}";
          LD_LIBRARY_PATH = linuxLibPath;

          shellHook = ''
            source .venv/bin/activate
            source .env
          '';
        };

        formatter = pkgs.nixfmt;
      }
    );
}
