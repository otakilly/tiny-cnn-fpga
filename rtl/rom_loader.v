`timescale 1ns/1ps

module rom_loader #(
    parameter integer NB_IMAGES = 50
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       go,
    input  wire [5:0] sel,
    output reg        img_we,
    output reg  [9:0] img_waddr,
    output reg  [7:0] img_wdata,
    output reg        done,
    output wire [3:0] cur_label
);
    (* romstyle = "M9K" *)   reg [7:0] rom_img [0:NB_IMAGES*784-1];
    (* ramstyle = "logic" *) reg [7:0] rom_lbl [0:NB_IMAGES-1];

    initial begin
        $readmemh("rom_images.mem", rom_img);
        $readmemh("rom_labels.mem", rom_lbl);
    end

    wire [5:0] sel_clamped = (sel < NB_IMAGES) ? sel : (NB_IMAGES - 1);
    assign cur_label = rom_lbl[sel_clamped][3:0];

    localparam [1:0] R_IDLE  = 2'd0,
                     R_FETCH = 2'd1,
                     R_DRAIN = 2'd2;

    reg [1:0]  state;
    reg [15:0] rom_addr;
    reg [7:0]  rom_q;
    reg [9:0]  rd_cnt;
    reg [9:0]  wr_cnt;
    reg        rd_valid;

    always @(posedge clk) begin
        rom_q <= rom_img[rom_addr];
    end

    always @(posedge clk) begin
        if (rst) begin
            state     <= R_IDLE;
            rom_addr  <= 16'd0;
            rd_cnt    <= 10'd0;
            wr_cnt    <= 10'd0;
            rd_valid  <= 1'b0;
            img_we    <= 1'b0;
            img_waddr <= 10'd0;
            img_wdata <= 8'd0;
            done      <= 1'b0;
        end else begin
            img_we <= 1'b0;
            done   <= 1'b0;

            case (state)
            R_IDLE: begin
                rd_valid <= 1'b0;
                if (go) begin
                    rom_addr <= sel_clamped * 16'd784;
                    rd_cnt   <= 10'd0;
                    wr_cnt   <= 10'd0;
                    state    <= R_FETCH;
                end
            end

            R_FETCH: begin
                rd_valid <= 1'b1;
                if (rd_valid) begin
                    img_we    <= 1'b1;
                    img_waddr <= wr_cnt;
                    img_wdata <= rom_q;
                    wr_cnt    <= wr_cnt + 10'd1;
                end

                if (rd_cnt == 10'd783) begin
                    state <= R_DRAIN;
                end else begin
                    rd_cnt   <= rd_cnt + 10'd1;
                    rom_addr <= rom_addr + 16'd1;
                end
            end

            R_DRAIN: begin
                img_we    <= 1'b1;
                img_waddr <= wr_cnt;
                img_wdata <= rom_q;
                rd_valid  <= 1'b0;
                done      <= 1'b1;
                state     <= R_IDLE;
            end

            default: state <= R_IDLE;
            endcase
        end
    end
endmodule
