{
  description = "magma - a GGUF runtime in Rust on Vulkan";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
    in {
      devShells = forAll (pkgs: {
        # On a Mac the Metal backend needs only Rust; the Vulkan tools are for Linux.
        default = pkgs.mkShell ({
          packages = with pkgs; [
            cargo
            rustc
            pkg-config
          ] ++ lib.optionals stdenv.hostPlatform.isLinux [
            shaderc.bin          # glslc
            spirv-tools          # spirv-val, spirv-opt
            vulkan-tools         # vulkaninfo
            vulkan-loader
            vulkan-validation-layers
          ];
        } // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          # ash loads libvulkan.so.1 at runtime.
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
          VK_LAYER_PATH = "${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d";
        });
      });
    };
}
