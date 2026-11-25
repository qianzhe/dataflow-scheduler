// Dual-broadcast add with reuse along two different dimensions:
//   Z[b, i, j] = X[b, i, j] + W[i, j] + V[b, j]
// X, Z: 32x256x4096 f16. W: 256x4096 (shared across b). V: 32x4096 (shared across i).
// Sized so a full per-core tile does not fit in the sample device's 1 MiB L1.
// grid = [4]: each core owns 8 batches.
//   - W does not depend on b -> reusable across the b loop.
//   - V does not depend on i -> reusable across the i loop.
// Whichever of b / i is inner, one of W / V is re-fetched, so the best loop
// order depends on the tile sizes.
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @dual_broadcast_add() attributes {grid = [4]} {
    %c0 = arith.constant 0 : index
    %bpc = arith.constant 8 : index
    %X_addr = arith.constant 0 : index
    %W_addr = arith.constant 67108864 : index
    %V_addr = arith.constant 69206016 : index
    %Z_addr = arith.constant 69468160 : index
    %id = ktdp.get_compute_tile_id : index
    %b0 = arith.muli %id, %bpc : index
    %X_view = ktdp.construct_memory_view %X_addr, sizes: [32, 256, 4096], strides: [1048576, 4096, 1] {coordinate_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 255 >= 0, d2 >= 0, -d2 + 4095 >= 0)>, memory_space = #ktdp.memory_space<global>} : memref<32x256x4096xf16>
    %W_view = ktdp.construct_memory_view %W_addr, sizes: [1, 256, 4096], strides: [1048576, 4096, 1] {coordinate_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 255 >= 0, d2 >= 0, -d2 + 4095 >= 0)>, memory_space = #ktdp.memory_space<global>} : memref<1x256x4096xf16>
    %V_view = ktdp.construct_memory_view %V_addr, sizes: [32, 1, 4096], strides: [4096, 4096, 1] {coordinate_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 + 4095 >= 0)>, memory_space = #ktdp.memory_space<global>} : memref<32x1x4096xf16>
    %Z_view = ktdp.construct_memory_view %Z_addr, sizes: [32, 256, 4096], strides: [1048576, 4096, 1] {coordinate_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 255 >= 0, d2 >= 0, -d2 + 4095 >= 0)>, memory_space = #ktdp.memory_space<global>} : memref<32x256x4096xf16>
    %Xt = ktdp.construct_access_tile %X_view[%b0, %c0, %c0] {access_tile_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 7 >= 0, d1 >= 0, -d1 + 255 >= 0, d2 >= 0, -d2 + 4095 >= 0)>, access_tile_order = affine_map<(d0, d1, d2) -> (d0, d1, d2)>} : memref<32x256x4096xf16> -> !ktdp.access_tile<8x256x4096xindex>
    %Wt = ktdp.construct_access_tile %W_view[%c0, %c0, %c0] {access_tile_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 255 >= 0, d2 >= 0, -d2 + 4095 >= 0)>, access_tile_order = affine_map<(d0, d1, d2) -> (d0, d1, d2)>} : memref<1x256x4096xf16> -> !ktdp.access_tile<1x256x4096xindex>
    %Vt = ktdp.construct_access_tile %V_view[%b0, %c0, %c0] {access_tile_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 7 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 + 4095 >= 0)>, access_tile_order = affine_map<(d0, d1, d2) -> (d0, d1, d2)>} : memref<32x1x4096xf16> -> !ktdp.access_tile<8x1x4096xindex>
    %Zt = ktdp.construct_access_tile %Z_view[%b0, %c0, %c0] {access_tile_set = affine_set<(d0, d1, d2) : (d0 >= 0, -d0 + 7 >= 0, d1 >= 0, -d1 + 255 >= 0, d2 >= 0, -d2 + 4095 >= 0)>, access_tile_order = affine_map<(d0, d1, d2) -> (d0, d1, d2)>} : memref<32x256x4096xf16> -> !ktdp.access_tile<8x256x4096xindex>
    %X = ktdp.load %Xt : !ktdp.access_tile<8x256x4096xindex> -> tensor<8x256x4096xf16>
    %W = ktdp.load %Wt : !ktdp.access_tile<1x256x4096xindex> -> tensor<1x256x4096xf16>
    %V = ktdp.load %Vt : !ktdp.access_tile<8x1x4096xindex> -> tensor<8x1x4096xf16>
    %e0 = tensor.empty() : tensor<8x256x4096xf16>
    %z = linalg.generic {
        indexing_maps = [affine_map<(b, i, j) -> (b, i, j)>,
                         affine_map<(b, i, j) -> (0, i, j)>,
                         affine_map<(b, i, j) -> (b, 0, j)>,
                         affine_map<(b, i, j) -> (b, i, j)>],
        iterator_types = ["parallel", "parallel", "parallel"]
      } ins(%X, %W, %V : tensor<8x256x4096xf16>, tensor<1x256x4096xf16>, tensor<8x1x4096xf16>)
        outs(%e0 : tensor<8x256x4096xf16>) attrs = {ktdf_arch.maps_to = "SFU"} {
    ^bb0(%x: f16, %w: f16, %v: f16, %o: f16):
      %s0 = arith.addf %x, %w : f16
      %s1 = arith.addf %s0, %v : f16
      linalg.yield %s1 : f16
    } -> tensor<8x256x4096xf16>
    ktdp.store %z, %Zt : tensor<8x256x4096xf16>, !ktdp.access_tile<8x256x4096xindex>
    return
  }
}
