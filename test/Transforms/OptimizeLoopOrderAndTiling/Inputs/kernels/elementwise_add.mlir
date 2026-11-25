// Elementwise add: Z = A + B over 256x1024 f16, 4 cores x 64 rows.
module {
  ktdf_arch.device @sample_device attributes {mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<global> = "DDR", #ktdp.memory_space<ct_local> = "L1">} import("../../../../Dialect/KTDFArch/sample_device.mlir")
  func.func @ew() attributes {grid = [4]} {
    %c0 = arith.constant 0 : index
    %rpc = arith.constant 64 : index
    %A_addr = arith.constant 0 : index
    %B_addr = arith.constant 1048576 : index
    %Z_addr = arith.constant 2097152 : index
    %id = ktdp.get_compute_tile_id : index
    %r0 = arith.muli %id, %rpc : index
    %A_view = ktdp.construct_memory_view %A_addr, sizes: [256, 1024], strides: [1024, 1] {coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 255 >= 0, d1 >= 0, -d1 + 1023 >= 0)>, memory_space = #ktdp.memory_space<global>} : memref<256x1024xf16>
    %B_view = ktdp.construct_memory_view %B_addr, sizes: [256, 1024], strides: [1024, 1] {coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 255 >= 0, d1 >= 0, -d1 + 1023 >= 0)>, memory_space = #ktdp.memory_space<global>} : memref<256x1024xf16>
    %Z_view = ktdp.construct_memory_view %Z_addr, sizes: [256, 1024], strides: [1024, 1] {coordinate_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 255 >= 0, d1 >= 0, -d1 + 1023 >= 0)>, memory_space = #ktdp.memory_space<global>} : memref<256x1024xf16>
    %At = ktdp.construct_access_tile %A_view[%r0, %c0] {access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 63 >= 0, d1 >= 0, -d1 + 1023 >= 0)>, access_tile_order = affine_map<(d0, d1) -> (d0, d1)>} : memref<256x1024xf16> -> !ktdp.access_tile<64x1024xindex>
    %Bt = ktdp.construct_access_tile %B_view[%r0, %c0] {access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 63 >= 0, d1 >= 0, -d1 + 1023 >= 0)>, access_tile_order = affine_map<(d0, d1) -> (d0, d1)>} : memref<256x1024xf16> -> !ktdp.access_tile<64x1024xindex>
    %Zt = ktdp.construct_access_tile %Z_view[%r0, %c0] {access_tile_set = affine_set<(d0, d1) : (d0 >= 0, -d0 + 63 >= 0, d1 >= 0, -d1 + 1023 >= 0)>, access_tile_order = affine_map<(d0, d1) -> (d0, d1)>} : memref<256x1024xf16> -> !ktdp.access_tile<64x1024xindex>
    %A = ktdp.load %At : !ktdp.access_tile<64x1024xindex> -> tensor<64x1024xf16>
    %B = ktdp.load %Bt : !ktdp.access_tile<64x1024xindex> -> tensor<64x1024xf16>
    %e0 = tensor.empty() : tensor<64x1024xf16>
        %z = linalg.add {ktdf_arch.maps_to = "SFU"} ins(%A, %B : tensor<64x1024xf16>, tensor<64x1024xf16>) outs(%e0 : tensor<64x1024xf16>) -> tensor<64x1024xf16>
    ktdp.store %z, %Zt : tensor<64x1024xf16>, !ktdp.access_tile<64x1024xindex>
    return
  }
}
