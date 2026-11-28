`timescale 1ns/1ps

module de10_top (
    input  wire       MAX10_CLK1_50,
    input  wire [1:0] KEY,
    input  wire [9:0] SW,
    output wire [9:0] LEDR,
    output wire [7:0] HEX0,
    output wire [7:0] HEX1,
    output wire [7:0] HEX2,
    output wire [7:0] HEX3,
    output wire [7:0] HEX4,
    output wire [7:0] HEX5
);
    `include "params.vh"

    wire clk = MAX10_CLK1_50;

    // power-on reset + SW[9]
    reg [3:0] por = 4'd0;
    always @(posedge clk) if (por != 4'hF) por <= por + 4'd1;

    reg sw9_m = 1'b0, sw9_s = 1'b0;
    always @(posedge clk) begin sw9_m <= SW[9]; sw9_s <= sw9_m; end
    wire rst = (por != 4'hF) | sw9_s;

    // 2-FF sync + falling edge detect on KEY[1:0] (active low)
    reg k0_m = 1'b1, k0_s = 1'b1, k0_d = 1'b1;
    reg k1_m = 1'b1, k1_s = 1'b1, k1_d = 1'b1;
    always @(posedge clk) begin
        k0_m <= KEY[0]; k0_s <= k0_m; k0_d <= k0_s;
        k1_m <= KEY[1]; k1_s <= k1_m; k1_d <= k1_s;
    end
    wire next_press = k0_d & ~k0_s;
    wire run_press  = k1_d & ~k1_s;

    wire         core_start, core_busy, core_done;
    wire [3:0]   core_pred;
    wire [319:0] core_logits;
    wire         rl_we, rl_done;
    wire [9:0]   rl_waddr;
    wire [7:0]   rl_wdata;
    wire [3:0]   cur_label;

    cnn_core u_core (
        .clk(clk), .rst(rst),
        .img_we(rl_we), .img_waddr(rl_waddr), .img_wdata(rl_wdata),
        .start(core_start), .busy(core_busy), .done(core_done),
        .logits_flat(core_logits), .pred(core_pred)
    );

    localparam [2:0] T_IDLE    = 3'd0,
                     T_LOADROM = 3'd1,
                     T_GO      = 3'd2,
                     T_RUN     = 3'd3,
                     T_RES     = 3'd4;
    reg [2:0] state;
    reg [5:0] img_idx;
    reg [3:0] idx_tens, idx_units;
    reg [3:0] pred_r;
    reg       have_res, ok_last;

    wire rl_go = (state == T_IDLE) && run_press;
    rom_loader #(.NB_IMAGES(NB_IMAGES_ROM)) u_rom (
        .clk(clk), .rst(rst), .go(rl_go), .sel(img_idx),
        .img_we(rl_we), .img_waddr(rl_waddr), .img_wdata(rl_wdata),
        .done(rl_done), .cur_label(cur_label)
    );

    assign core_start = (state == T_GO);

    always @(posedge clk) begin
        if (rst) begin
            state     <= T_IDLE;
            img_idx   <= 6'd0;
            idx_tens  <= 4'd0;
            idx_units <= 4'd0;
            pred_r    <= 4'hE;
            have_res  <= 1'b0;
            ok_last   <= 1'b0;
        end else begin
            case (state)
            T_IDLE: begin
                if (next_press) begin
                    pred_r   <= 4'hE;
                    have_res <= 1'b0;
                    ok_last  <= 1'b0;
                    if (img_idx == NB_IMAGES_ROM - 1) begin
                        img_idx   <= 6'd0;
                        idx_tens  <= 4'd0;
                        idx_units <= 4'd0;
                    end else begin
                        img_idx <= img_idx + 6'd1;
                        if (idx_units == 4'd9) begin
                            idx_units <= 4'd0;
                            idx_tens  <= idx_tens + 4'd1;
                        end else begin
                            idx_units <= idx_units + 4'd1;
                        end
                    end
                end else if (run_press) begin
                    state <= T_LOADROM;
                end
            end

            T_LOADROM: if (rl_done)   state <= T_GO;
            T_GO:                     state <= T_RUN;
            T_RUN:     if (core_done) state <= T_RES;

            T_RES: begin
                pred_r   <= core_pred;
                ok_last  <= (core_pred == cur_label);
                have_res <= 1'b1;
                state    <= T_IDLE;
            end

            default: state <= T_IDLE;
            endcase
        end
    end

    seg7 u_h5 (.d(idx_tens),  .seg(HEX5));
    seg7 u_h4 (.d(idx_units), .seg(HEX4));
    seg7 u_h3 (.d(4'hF),      .seg(HEX3));
    seg7 u_h2 (.d(cur_label), .seg(HEX2));
    seg7 u_h1 (.d(4'hE),      .seg(HEX1));
    seg7 u_h0 (.d(pred_r),    .seg(HEX0));

    assign LEDR[0]   = have_res &  ok_last;
    assign LEDR[1]   = have_res & ~ok_last;
    assign LEDR[2]   = (state != T_IDLE);
    assign LEDR[9:3] = 7'd0;

endmodule


// 7-segment decoder for DE10-Lite (active low, 4'hE = '-', other = off)
module seg7 (
    input  wire [3:0] d,
    output reg  [7:0] seg
);
    reg [6:0] c;

    always @(*) begin
        case (d)
            4'd0:    c = 7'h3F;
            4'd1:    c = 7'h06;
            4'd2:    c = 7'h5B;
            4'd3:    c = 7'h4F;
            4'd4:    c = 7'h66;
            4'd5:    c = 7'h6D;
            4'd6:    c = 7'h7D;
            4'd7:    c = 7'h07;
            4'd8:    c = 7'h7F;
            4'd9:    c = 7'h6F;
            4'hE:    c = 7'h40; // '-'
            default: c = 7'h00; // off
        endcase
        seg = {1'b1, ~c};
    end
endmodule
