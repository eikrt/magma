{
  description = "magma - a GGUF runtime in Rust on Vulkan";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAll = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
    in {
      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            shaderc.bin          # glslc
            spirv-tools          # spirv-val, spirv-opt
            vulkan-tools         # vulkaninfo
            vulkan-loader
            vulkan-validation-layers
            pkg-config
          ];
          # ash loads libvulkan.so.1 at runtime.
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.vulkan-loader ];
          VK_LAYER_PATH = "${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d";
        };
      });
    };
}
