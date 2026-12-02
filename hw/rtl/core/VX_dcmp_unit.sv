// Copyright © 2019-2026
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

`include "VX_define.vh"

`ifdef VX_CFG_EXT_DCMP_ENABLE

// The LSU block's DCMP path.
// DCMP.LD: a request keeps its lanes' rs2 scales in a slot whose index the caller
// carries to the response; the response's bytes then go through VX_dcmp_decode, and
// the slot is freed on the request's last response.
// DCMP.R3: the codes are a 6-bit field of a register, two 3-bit codes, so there is
// no request: the same decoders take the field, when no response needs them.
// What enters the decoders is registered, so neither the response's byte select and
// scale read nor the field select shares a cycle with the decoders' lookup. The whole
// pipeline stalls together, so the caller must drain its output before accepting
// another input.
module VX_dcmp_unit import VX_gpu_pkg::*; #(
    parameter NUM_LANES = 1,
    parameter SIZE      = 1,
    parameter TAGW      = 1,
    parameter LATENCY   = `VX_CFG_DCMP_LATENCY, // the input register and the decoders
    parameter ADDRW     = `LOG2UP(SIZE)
) (
    input wire                          clk,
    input wire                          reset,

    input wire [DCMP_LUT_BITS-1:0]      lut,

    // request: one slot per DCMP.LD memory request
    input wire                          req_fire,
    input wire [NUM_LANES-1:0][31:0]    req_scale,
    output wire [ADDRW-1:0]             req_slot,
    output wire                         req_full,

    // response from memory
    input wire                          rsp_valid_in,
    output wire                         rsp_ready_in,
    input wire [ADDRW-1:0]              rsp_slot,
    input wire                          rsp_eop,
    input wire [NUM_LANES-1:0][7:0]     rsp_bytes,
    input wire [TAGW-1:0]               rsp_tag_in,

    // register-source decode; loses to a response
    input wire                          reg_valid,
    output wire                         reg_ready,
    input wire [2:0]                    reg_field,
    input wire [NUM_LANES-1:0][31:0]    reg_word,
    input wire [NUM_LANES-1:0][31:0]    reg_scale,
    input wire [TAGW-1:0]               reg_tag,

    // decoded result: two fp16 per lane
    output wire                         rsp_valid_out,
    input wire                          rsp_ready_out,
    output wire [NUM_LANES-1:0][31:0]   rsp_data_out,
    output wire [TAGW-1:0]              rsp_tag_out
);
    `STATIC_ASSERT (LATENCY >= 3, ("VX_CFG_DCMP_LATENCY=%0d: the decoders take 2 cycles and their input 1", LATENCY))

    wire enable = ~(rsp_valid_out && ~rsp_ready_out);
    wire rsp_fire = rsp_valid_in && enable;
    assign reg_ready = enable && ~rsp_valid_in;

    VX_allocator #(
        .SIZE (SIZE)
    ) allocator (
        .clk          (clk),
        .reset        (reset),
        .acquire_en   (req_fire),
        .acquire_addr (req_slot),
        .release_en   (rsp_fire && rsp_eop),
        .release_addr (rsp_slot),
        `UNUSED_PIN   (empty),
        .full         (req_full)
    );

    wire [NUM_LANES-1:0][31:0] rsp_scale;

    VX_dp_ram #(
        .DATAW    (NUM_LANES * 32),
        .SIZE     (SIZE),
        .OUT_REG  (0),
        .LUTRAM   (1),
        .RDW_MODE ("R")
    ) scale_store (
        .clk   (clk),
        .reset (reset),
        .read  (1'b1),
        .write (req_fire),
        .wren  (1'b1),
        .waddr (req_slot),
        .wdata (req_scale),
        .raddr (rsp_slot),
        .rdata (rsp_scale)
    );

    // a 6-bit field holds two 3-bit codes, in the low half of each nibble
    wire [4:0] reg_shift = 5'(reg_field * 5'd6);
    wire [NUM_LANES-1:0][7:0] sel_codes;
    wire [NUM_LANES-1:0][31:0] sel_scale;

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_select
        wire [31:0] reg_shifted = reg_word[i] >> reg_shift;
        `UNUSED_VAR (reg_shifted[31:6])
        assign sel_codes[i] = rsp_valid_in ? rsp_bytes[i] : {1'b0, reg_shifted[5:3], 1'b0, reg_shifted[2:0]};
        assign sel_scale[i] = rsp_valid_in ? rsp_scale[i] : reg_scale[i];
    end

    wire [NUM_LANES-1:0][7:0] in_codes;
    wire [NUM_LANES-1:0][31:0] in_scale;
    wire in_valid;
    wire [TAGW-1:0] in_tag;

    VX_pipe_register #(
        .DATAW  (1 + TAGW + NUM_LANES * (8 + 32)),
        .RESETW (1),
        .DEPTH  (1)
    ) in_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({rsp_valid_in || reg_valid, rsp_valid_in ? rsp_tag_in : reg_tag, sel_codes, sel_scale}),
        .data_out ({in_valid, in_tag, in_codes, in_scale})
    );

    for (genvar i = 0; i < NUM_LANES; ++i) begin : g_decode
        VX_dcmp_decode #(
            .LATENCY (LATENCY - 1)
        ) decode (
            .clk    (clk),
            .reset  (reset),
            .enable (enable),
            .lut    (lut),
            .data   (in_codes[i]),
            .scale  (in_scale[i]),
            .result (rsp_data_out[i])
        );
    end

    VX_pipe_register #(
        .DATAW  (1 + TAGW),
        .RESETW (1),
        .DEPTH  (LATENCY - 1)
    ) pipe_reg (
        .clk      (clk),
        .reset    (reset),
        .enable   (enable),
        .data_in  ({in_valid, in_tag}),
        .data_out ({rsp_valid_out, rsp_tag_out})
    );

    assign rsp_ready_in = enable;

endmodule

`endif
