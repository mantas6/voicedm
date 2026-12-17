{
  description = "voicedm: hands-free voice conversation with a local LLM";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
      pyproject-build-systems,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      nixosModules = rec {
        voicedm = import ./nix/module.nix { inherit (self) packages; };
        default = voicedm;
      };

      packages = forAllSystems (pkgs: rec {
        voicedm = pkgs.callPackage ./nix/package.nix {
          inherit pyproject-nix uv2nix pyproject-build-systems;
        };
        default = voicedm;
      });

      checks = forAllSystems (
        pkgs:
        let
          inherit (pkgs) lib;
          package = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
          python = "${package.devVenv}/bin/python";
          source = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions [
              ./pyproject.toml
              ./src
              ./tests
              ./scripts
              ./nix/upstream_stub.py
            ];
          };
          # pytest and ruff from the locked dev environment, against a copy of the
          # source (pytest imports the installed voicedm, as the service does).
          inSource =
            name: script:
            pkgs.runCommand "voicedm-${name}" { } ''
              cp -r ${source} src && chmod -R u+w src && cd src
              export HOME=$TMPDIR
              # The sandbox points this at a missing file; the clients the tests
              # build (never connecting) then fail to load a CA bundle.
              unset SSL_CERT_FILE
              ${script}
              touch $out
            '';
        in
        {
          inherit package;
          pytest = inSource "pytest" "${python} -m pytest -p no:cacheprovider";
          ruff = inSource "ruff" ''
            ${python} -m ruff check --no-cache
            ${python} -m ruff format --check --no-cache
          '';
          # A configuration that still sets the old single `ollamaUrl` evaluates,
          # and the service gets that URL.
          module-ollama-url =
            let
              nixos = pkgs.nixos {
                imports = [ self.nixosModules.default ];
                services.voicedm = {
                  enable = true;
                  ollamaUrl = "http://ollama.example.lan:11434";
                };
                boot.isContainer = true;
                system.stateVersion = "25.11";
              };
              url = nixos.config.systemd.services.voicedm.environment.VOICEDM_OLLAMA_URL;
            in
            assert url == "http://ollama.example.lan:11434";
            pkgs.runCommand "voicedm-module-ollama-url" { } "touch $out";
          # Parakeet is offered by default, as the fp32 build, and can be switched off
          # or set to the int8 build.
          module-parakeet =
            let
              parakeet =
                settings:
                (pkgs.nixos {
                  imports = [ self.nixosModules.default ];
                  services.voicedm = {
                    enable = true;
                  }
                  // settings;
                  boot.isContainer = true;
                  system.stateVersion = "25.11";
                }).config.systemd.services.voicedm.environment.VOICEDM_PARAKEET;
            in
            assert parakeet { } == "fp32";
            assert parakeet { parakeet.variant = "int8"; } == "int8";
            assert parakeet { parakeet.enable = false; } == "off";
            pkgs.runCommand "voicedm-module-parakeet" { } "touch $out";
          # The OpenRouter options become the service's environment, and an empty
          # list of Ollama servers configures none ("off").
          module-openrouter =
            let
              environment =
                settings:
                (pkgs.nixos {
                  imports = [ self.nixosModules.default ];
                  services.voicedm = {
                    enable = true;
                  }
                  // settings;
                  boot.isContainer = true;
                  system.stateVersion = "25.11";
                }).config.systemd.services.voicedm.environment;
              defaults = environment { };
              set = environment {
                ollamaUrls = [ ];
                openrouter = {
                  models = [
                    "vendor/model-a"
                    "vendor/model-b:free"
                  ];
                  allowDataCollection = true;
                };
              };
            in
            assert defaults.VOICEDM_OLLAMA_URL == "http://localhost:11434";
            assert defaults.VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION == "false";
            assert !(defaults ? VOICEDM_OPENROUTER_MODELS);
            assert set.VOICEDM_OLLAMA_URL == "off";
            assert set.VOICEDM_OPENROUTER_MODELS == "vendor/model-a,vendor/model-b:free";
            assert set.VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION == "true";
            pkgs.runCommand "voicedm-module-openrouter" { } "touch $out";
          vm-test = import ./nix/vm-test.nix {
            inherit pkgs;
            module = self.nixosModules.default;
            callClientPython = python;
          };
        }
      );

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.python313
            pkgs.uv
            pkgs.ffmpeg
            pkgs.ruff
          ];
          env = {
            # Use the shell's Python instead of letting uv download one.
            UV_PYTHON = "${pkgs.python313}/bin/python3";
            UV_PYTHON_DOWNLOADS = "never";
            # Binary wheels (av, onnxruntime, ctranslate2) link against these.
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
              pkgs.stdenv.cc.cc.lib
              pkgs.zlib
            ];
          };
        };
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
