`timescale 1ns/1ps

module cnn_core (
    input  wire         clk,
    input  wire         rst,

    input  wire         img_we,
    input  wire [9:0]   img_waddr,
    input  wire [7:0]   img_wdata,

    input  wire         start,
    output reg          busy,
    output reg          done,

    output wire [319:0] logits_flat,
    output reg  [3:0]   pred
);

    `include "params.vh"

    localparam integer TAILLE_POOL = NB_FILTRES * 169;
    localparam integer TAILLE_W1   = NB_FILTRES * 9;
    localparam integer TAILLE_W2   = TAILLE_POOL * 10;

    wire [31:0] m1_u = REQUANT_M1;

    localparam [3:0] S_IDLE        = 4'd0,
                     S_CONV_ISSUE  = 4'd1,
                     S_CONV_DRAIN  = 4'd2,
                     S_CONV_REQ1   = 4'd3,
                     S_CONV_FIN    = 4'd4,
                     S_DENSE_ISSUE = 4'd5,
                     S_DENSE_DRAIN = 4'd6,
                     S_ARGMAX      = 4'd7,
                     S_DONE        = 4'd8;

    reg [3:0] state;

    reg [2:0]  f;
    reg [3:0]  py, px;
    reg [1:0]  q;
    reg [1:0]  u, v;
    reg        mac_v;
    reg signed [31:0] acc;
    reg [63:0] prod_r;
    reg [7:0]  max_reg;
    reg [10:0] pool_wptr;

    reg [10:0] d_i;
    reg [3:0]  d_k;
    reg [3:0]  d_kd;
    reg        d_v;
    reg [13:0] w2_addr;
    reg signed [31:0] acc2 [0:9];

    reg [3:0]  a_k;
    reg signed [31:0] best_val;
    reg [3:0]  best_idx;
    reg signed [31:0] logit_r [0:9];

    integer n;

    // input image RAM (M9K)
    reg [7:0] img_mem [0:783];
    reg [7:0] img_q;
    wire [9:0] img_raddr = ((py*2 + q[1] + u) * 28) + (px*2 + q[0] + v);

    always @(posedge clk) begin
        if (img_we) img_mem[img_waddr] <= img_wdata;
        img_q <= img_mem[img_raddr];
    end

    // conv weights + biases
    reg signed [7:0] w1_rom [0:TAILLE_W1-1];
    reg signed [7:0] w1_q;
    wire [8:0] w1_raddr = f*9 + u*3 + v;

    initial $readmemh("W1.mem", w1_rom);
    always @(posedge clk) w1_q <= w1_rom[w1_raddr];

    (* ramstyle = "logic" *) reg signed [31:0] b1_rom [0:NB_FILTRES-1];
    initial $readmemh("b1.mem", b1_rom);
    wire signed [31:0] b1_val = b1_rom[f];

    // pooled feature map RAM (M9K)
    reg [7:0] pool_mem [0:TAILLE_POOL-1];
    reg [7:0] pool_q;
    wire       pool_we;
    wire [7:0] pool_wdata;

    always @(posedge clk) begin
        if (pool_we) pool_mem[pool_wptr] <= pool_wdata;
        pool_q <= pool_mem[d_i];
    end

    // dense weights (M9K) + biases
    (* romstyle = "M9K" *) reg signed [7:0] w2_rom [0:TAILLE_W2-1];
    reg signed [7:0] w2_q;

    initial $readmemh("W2.mem", w2_rom);
    always @(posedge clk) w2_q <= w2_rom[w2_addr];

    (* ramstyle = "logic" *) reg signed [31:0] b2_rom [0:9];
    initial $readmemh("b2.mem", b2_rom);

    // 2-stage requantization pipeline
    wire signed [31:0] acc_b    = acc + b1_val;
    wire        [31:0] acc_relu = acc_b[31] ? 32'd0 : acc_b;
    wire        [63:0] prod_c   = acc_relu * m1_u;

    wire        [63:0] rnd      = prod_r + (64'd1 << (REQUANT_SHIFT1 - 1));
    wire        [63:0] shifted  = rnd >> REQUANT_SHIFT1;
    wire        [7:0]  a8       = (shifted > 64'd255) ? 8'd255 : shifted[7:0];
    wire        [7:0]  new_max  = (q == 2'd0) ? a8 : ((a8 > max_reg) ? a8 : max_reg);

    assign pool_we    = (state == S_CONV_FIN) && (q == 2'd3);
    assign pool_wdata = new_max;

    wire signed [31:0] lg     = acc2[a_k] + b2_rom[a_k];
    wire               better = (a_k == 4'd0) || (lg > best_val);

    genvar g;
    generate
        for (g = 0; g < 10; g = g + 1) begin : g_logits
            assign logits_flat[g*32 +: 32] = logit_r[g];
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            state     <= S_IDLE;
            busy      <= 1'b0;
            done      <= 1'b0;
            pred      <= 4'd0;
            f <= 0; py <= 0; px <= 0; q <= 0; u <= 0; v <= 0;
            mac_v     <= 1'b0;
            acc       <= 32'sd0;
            prod_r    <= 64'd0;
            max_reg   <= 8'd0;
            pool_wptr <= 11'd0;
            d_i <= 0; d_k <= 0; d_kd <= 0; d_v <= 1'b0; w2_addr <= 0;
            a_k <= 0; best_val <= 0; best_idx <= 0;
            for (n = 0; n < 10; n = n + 1) begin
                acc2[n]    <= 32'sd0;
                logit_r[n] <= 32'sd0;
            end
        end else begin
            case (state)

            S_IDLE, S_DONE: begin
                if (start) begin
                    state <= S_CONV_ISSUE;
                    busy  <= 1'b1;
                    done  <= 1'b0;
                    f <= 0; py <= 0; px <= 0; q <= 0; u <= 0; v <= 0;
                    mac_v     <= 1'b0;
                    acc       <= 32'sd0;
                    pool_wptr <= 11'd0;
                end
            end

            S_CONV_ISSUE: begin // 3x3 conv MAC loop
                mac_v <= 1'b1;
                if (mac_v)
                    acc <= acc + $signed({1'b0, img_q}) * w1_q; // img_q is unsigned, cast to signed

                if (v == 2'd2) begin
                    v <= 2'd0;
                    if (u == 2'd2) begin
                        u     <= 2'd0;
                        state <= S_CONV_DRAIN;
                    end else
                        u <= u + 2'd1;
                end else
                    v <= v + 2'd1;
            end

            S_CONV_DRAIN: begin // last MAC (1-cycle M9K read latency)
                acc   <= acc + $signed({1'b0, img_q}) * w1_q;
                mac_v <= 1'b0;
                state <= S_CONV_REQ1;
            end

            S_CONV_REQ1: begin // stage 1: ReLU + multiply by M1
                prod_r <= prod_c;
                state  <= S_CONV_FIN;
            end

            S_CONV_FIN: begin // stage 2: round, shift, 2x2 maxpool
                max_reg <= new_max;
                acc     <= 32'sd0;
                state   <= S_CONV_ISSUE;

                if (q == 2'd3) begin
                    q         <= 2'd0;
                    pool_wptr <= pool_wptr + 11'd1;
                    if (px == 4'd12) begin
                        px <= 4'd0;
                        if (py == 4'd12) begin
                            py <= 4'd0;
                            if (f == NB_FILTRES - 1) begin
                                state   <= S_DENSE_ISSUE;
                                d_i     <= 11'd0;
                                d_k     <= 4'd0;
                                w2_addr <= 14'd0;
                                d_v     <= 1'b0;
                                for (n = 0; n < 10; n = n + 1)
                                    acc2[n] <= 32'sd0;
                            end else
                                f <= f + 3'd1;
                        end else
                            py <= py + 4'd1;
                    end else
                        px <= px + 4'd1;
                end else
                    q <= q + 2'd1;
            end

            S_DENSE_ISSUE: begin // dense layer MAC
                d_v     <= 1'b1;
                d_kd    <= d_k;
                w2_addr <= w2_addr + 14'd1;
                if (d_v)
                    acc2[d_kd] <= acc2[d_kd] + $signed({1'b0, pool_q}) * w2_q;

                if (d_k == 4'd9) begin
                    d_k <= 4'd0;
                    if (d_i == TAILLE_POOL - 1)
                        state <= S_DENSE_DRAIN;
                    else
                        d_i <= d_i + 11'd1;
                end else
                    d_k <= d_k + 4'd1;
            end

            S_DENSE_DRAIN: begin
                acc2[d_kd] <= acc2[d_kd] + $signed({1'b0, pool_q}) * w2_q;
                d_v   <= 1'b0;
                a_k   <= 4'd0;
                state <= S_ARGMAX;
            end

            S_ARGMAX: begin
                logit_r[a_k] <= lg;
                if (better) begin
                    best_val <= lg;
                    best_idx <= a_k;
                end
                if (a_k == 4'd9) begin
                    pred  <= better ? a_k : best_idx;
                    busy  <= 1'b0;
                    done  <= 1'b1;
                    state <= S_DONE;
                end else
                    a_k <= a_k + 4'd1;
            end

            default: state <= S_IDLE;
            endcase
        end
    end

endmodule
