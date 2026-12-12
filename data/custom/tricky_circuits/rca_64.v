module rca_64 (
    input  wire [63:0] a,
    input  wire [63:0] b,
    input  wire        cin,
    output wire [63:0] sum,
    output wire        cout
);
    wire [64:0] c;
    assign c[0] = cin;
    genvar i;
    generate
        for (i = 0; i < 64; i = i + 1) begin : full_adders
            assign sum[i] = a[i] ^ b[i] ^ c[i];
            assign c[i+1] = (a[i] & b[i]) | (b[i] & c[i]) | (a[i] & c[i]);
        end
    endgenerate
    assign cout = c[64];
endmodule
