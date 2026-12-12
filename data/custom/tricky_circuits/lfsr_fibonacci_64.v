module lfsr_fibonacci_64 (
    input  wire        clk,
    input  wire        rst_n,
    output wire [63:0] q
);
    reg [63:0] r;
    wire feedback = r[63] ^ r[62] ^ r[60] ^ r[59];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r <= 64'hACE1_CAFE_BABE_FACE;
        else
            r <= {r[62:0], feedback};
    end
    assign q = r;
endmodule
