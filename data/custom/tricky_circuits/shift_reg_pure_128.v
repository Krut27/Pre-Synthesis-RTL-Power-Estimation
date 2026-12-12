module shift_reg_pure_128 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        d_in,
    output wire        d_out,
    output wire [127:0] q_all
);
    reg [127:0] r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r <= 128'b0;
        else
            r <= {r[126:0], d_in};
    end
    assign d_out = r[127];
    assign q_all = r;
endmodule
