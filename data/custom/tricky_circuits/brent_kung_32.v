module brent_kung_32 (
    input  wire [31:0] a,
    input  wire [31:0] b,
    input  wire        cin,
    output wire [31:0] sum,
    output wire        cout
);
    // Behavioral description mapped structurally via logic synthesis
    wire [32:0] full_sum = a + b + cin;
    assign sum = full_sum[31:0];
    assign cout = full_sum[32];
endmodule
