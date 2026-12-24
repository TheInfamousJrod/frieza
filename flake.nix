{
  description = "Frieza: Linux RTX 3090 (SM86) LLM optimization suite";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in {
      packages = forAllSystems (pkgs: rec {
        frieza = pkgs.python3Packages.buildPythonApplication {
          pname = "frieza";
          version = "0.1.5";
          pyproject = true;
          src = ./.;
          build-system = [ pkgs.python3Packages.setuptools ];
          dependencies = [];
          doCheck = true;
          checkPhase = ''
            python3 -m unittest discover -s tests -v
          '';
          postInstall = ''
            install -Dm644 packaging/frieza.1 $out/share/man/man1/frieza.1
          '';
          meta = with pkgs.lib; {
            description = "Linux RTX 3090 (SM86) LLM optimization suite";
            homepage = "https://github.com/TheInfamousJrod/frieza";
            license = licenses.asl20;
            platforms = platforms.linux;
            mainProgram = "frieza";
          };
        };
        default = frieza;
      });

      apps = forAllSystems (pkgs: {
        default = {
          type = "app";
          program = "${self.packages.${pkgs.system}.frieza}/bin/frieza";
        };
      });
    };
}
