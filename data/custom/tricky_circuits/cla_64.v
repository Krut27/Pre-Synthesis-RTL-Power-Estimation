module cla_64 (
    input  wire [63:0] a,
    input  wire [63:0] b,
    input  wire        cin,
    output wire [63:0] sum,
    output wire        cout
);
    wire [63:0] g = a & b;
    wire [63:0] p = a ^ b;
    wire [64:0] c;
    assign c[0] = cin;
    genvar i;
    generate
        for (i = 0; i < 64; i = i + 1) begin : carry_chain
            assign c[i+1] = g[i] | (p[i] & c[i]);
            assign sum[i] = p[i] ^ c[i];
        end
    endgenerate
    assign cout = c[64];
endmodule
