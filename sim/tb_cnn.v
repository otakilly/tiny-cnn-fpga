`timescale 1ns/1ps

module tb_cnn;

    `include "params.vh"

    parameter NB_RUN = 20;
    localparam integer TAILLE_POOL = NB_FILTRES * 169;

    reg clk = 1'b0;
    always #10 clk = ~clk;  // 50 MHz

    reg         rst, start, img_we;
    reg  [9:0]  img_waddr;
    reg  [7:0]  img_wdata;
    wire        busy, done;
    wire [319:0] logits_flat;
    wire [3:0]  pred;

    cnn_core dut (
        .clk(clk), .rst(rst),
        .img_we(img_we), .img_waddr(img_waddr), .img_wdata(img_wdata),
        .start(start), .busy(busy), .done(done),
        .logits_flat(logits_flat), .pred(pred)
    );

    reg [7:0]  images     [0:NB_IMAGES_TEST*784-1];
    reg [31:0] logits_exp [0:NB_IMAGES_TEST*10-1];
    reg [7:0]  pred_exp   [0:NB_IMAGES_TEST-1];
    reg [7:0]  labels     [0:NB_IMAGES_TEST-1];
    reg [7:0]  pool_exp   [0:NB_IMAGES_DEBUG*TAILLE_POOL-1];

    initial begin
        $readmemh("test_images.mem",     images);
        $readmemh("expected_logits.mem", logits_exp);
        $readmemh("expected_pred.mem",   pred_exp);
        $readmemh("test_labels.mem",     labels);
        $readmemh("expected_pool.mem",   pool_exp);
    end

    integer n, k, i;
    integer cycles, cycles_first;
    integer err_logits, err_pred, err_pool, ok_label;
    reg signed [31:0] lg_dut, lg_exp;
    reg [7:0] p_exp;

    initial begin
        rst = 1'b1; start = 1'b0; img_we = 1'b0; img_waddr = 10'd0; img_wdata = 8'd0;
        err_logits = 0; err_pred = 0; err_pool = 0; ok_label = 0; cycles_first = 0;

        repeat (5) @(posedge clk);
        rst <= 1'b0;
        @(posedge clk);

        for (n = 0; n < NB_RUN; n = n + 1) begin
            for (i = 0; i < 784; i = i + 1) begin
                @(posedge clk);
                img_we    <= 1'b1;
                img_waddr <= i;
                img_wdata <= images[n*784 + i];
            end
            @(posedge clk);
            img_we <= 1'b0;

            @(posedge clk); start <= 1'b1;
            @(posedge clk); start <= 1'b0;

            cycles = 0;
            @(posedge clk); #1;
            while (!done) begin
                @(posedge clk); #1;
                cycles = cycles + 1;
                if (cycles > 200000) begin
                    $display("timeout on image %0d", n);
                    $finish;
                end
            end
            if (n == 0) cycles_first = cycles;

            for (k = 0; k < 10; k = k + 1) begin
                lg_dut = logits_flat[k*32 +: 32];
                lg_exp = logits_exp[n*10 + k];
                if (lg_dut !== lg_exp) begin
                    err_logits = err_logits + 1;
                    if (err_logits <= 10)
                        $display("mismatch img %0d logit %0d: dut=%0d exp=%0d", n, k, lg_dut, lg_exp);
                end
            end

            p_exp = pred_exp[n];
            if (pred !== p_exp[3:0]) err_pred = err_pred + 1;
            if (pred == labels[n])   ok_label = ok_label + 1;

            if (n < NB_IMAGES_DEBUG) begin
                for (i = 0; i < TAILLE_POOL; i = i + 1) begin
                    if (dut.pool_mem[i] !== pool_exp[n*TAILLE_POOL + i]) begin
                        err_pool = err_pool + 1;
                        if (err_pool <= 10)
                            $display("mismatch pool img %0d idx %0d: dut=%0d exp=%0d",
                                     n, i, dut.pool_mem[i], pool_exp[n*TAILLE_POOL + i]);
                    end
                end
            end

            $display("img %2d: pred=%0d label=%0d (%0d cycles)", n, pred, labels[n], cycles);
        end

        $display("\nsimulated %0d images | acc: %0d/%0d | latency: %0d cycles (%0d us @ 50 MHz)",
                 NB_RUN, ok_label, NB_RUN, cycles_first, cycles_first / 50);
        $display("errors -> logits: %0d, pred: %0d, pool: %0d", err_logits, err_pred, err_pool);
        if (err_logits == 0 && err_pred == 0 && err_pool == 0)
            $display("PASS (bit-exact match with python)");
        else
            $display("FAIL");
        $finish;
    end

endmodule
