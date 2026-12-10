// RUN: triton-opt %s --verify-diagnostics --split-input-file
func.func @copy_launch(%handle: i32, %flash: i32, %dram: i32, %private: i32,
                       %out: i32, %n: i32, %delta: i32) {
  %staged = "coral_mem.copy"(%flash, %dram) {
    bytes = 64 : i32, from_region = "hbf", to_region = "dram"
  } : (i32, i32) -> !coral_rt.event
  %ready = "coral_mem.copy"(%dram, %private, %staged) {
    bytes = 64 : i32, from_region = "dram", to_region = "dtcm", owner = 0 : i32
  } : (i32, i32, !coral_rt.event) -> !coral_rt.event
  %done = "coral_rt.launch"(%out, %private, %n, %delta, %ready) {
    kernel = @grid_ids, grid = array<i32: 5, 13, 1>, core_mask = 1 : i32,
    operandSegmentSizes = array<i32: 4, 1>
  } : (i32, i32, i32, i32, !coral_rt.event) -> !coral_rt.event
  "coral_rt.wait"(%done) : (!coral_rt.event) -> ()
  return
}

// -----
func.func @bad_mask(%arg: i32) {
  // expected-error @+1 {{requires a nonzero four-bit core mask}}
  %bad = "coral_rt.launch"(%arg, %arg, %arg, %arg) {
    kernel = @grid_ids, grid = array<i32: 5, 13, 1>, core_mask = 16 : i32,
    operandSegmentSizes = array<i32: 4, 0>
  } : (i32, i32, i32, i32) -> !coral_rt.event
  return
}

// -----
func.func @bad_owner(%dram: i32, %private: i32) {
  // expected-error @+1 {{requires a valid owner exactly when using DTCM}}
  %bad = "coral_mem.copy"(%dram, %private) {
    bytes = 4 : i32, from_region = "dram", to_region = "dtcm"
  } : (i32, i32) -> !coral_rt.event
  return
}

// -----
func.func @bad_route(%flash: i32, %dram: i32) {
  // expected-error @+1 {{requires an HBF-to-DRAM or DRAM/DTCM route}}
  %bad = "coral_mem.copy"(%dram, %flash) {
    bytes = 4 : i32, from_region = "dram", to_region = "hbf"
  } : (i32, i32) -> !coral_rt.event
  return
}
