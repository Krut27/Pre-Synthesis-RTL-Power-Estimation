module kogge_stone_32 (
    input  wire [31:0] a,
    input  wire [31:0] b,
    input  wire        cin,
    output wire [31:0] sum,
    output wire        cout
);
    wire [31:0] g0 = a & b;
    wire [31:0] p0 = a ^ b;
    
    // Stage 1 (delta = 1)
    wire [31:0] g1, p1;
    assign g1[0] = g0[0];
    assign p1[0] = p0[0];
    genvar i1;
    generate
        for (i1 = 1; i1 < 32; i1 = i1 + 1) begin : s1
            assign g1[i1] = g0[i1] | (p0[i1] & g0[i1-1]);
            assign p1[i1] = p0[i1] & p0[i1-1];
        end
    endgenerate
    
    // Stage 2 (delta = 2)
    wire [31:0] g2, p2;
    assign g2[1:0] = g1[1:0];
    assign p2[1:0] = p1[1:0];
    genvar i2;
    generate
        for (i2 = 2; i2 < 32; i2 = i2 + 1) begin : s2
            assign g2[i2] = g1[i2] | (p1[i2] & g1[i2-2]);
            assign p2[i2] = p1[i2] & p1[i2-2];
        end
    endgenerate
    
    // Stage 3 (delta = 4)
    wire [31:0] g3, p3;
    assign g3[3:0] = g2[3:0];
    assign p3[3:0] = p2[3:0];
    genvar i3;
    generate
        for (i3 = 4; i3 < 32; i3 = i3 + 1) begin : s3
            assign g3[i3] = g2[i3] | (p2[i3] & g2[i3-4]);
            assign p3[i3] = p2[i3] & p2[i3-4];
        end
    endgenerate

    // Stage 4 (delta = 8)
    wire [31:0] g4, p4;
    assign g4[7:0] = g3[7:0];
    assign p4[7:0] = p3[7:0];
    genvar i4;
    generate
        for (i4 = 8; i4 < 32; i4 = i4 + 1) begin : s4
            assign g4[i4] = g3[i4] | (p3[i4] & g3[i4-8]);
            assign p4[i4] = p3[i4] & p3[i4-8];
        end
    endgenerate

    // Stage 5 (delta = 16)
    wire [31:0] g5;
    assign g5[15:0] = g4[15:0];
    genvar i5;
    generate
        for (i5 = 16; i5 < 32; i5 = i5 + 1) begin : s5
            assign g5[i5] = g4[i5] | (p4[i5] & g4[i5-16]);
        end
    endgenerate

    wire [32:0] c;
    assign c[0] = cin;
    assign c[32:1] = g5;
    assign sum = p0 ^ c[31:0];
    assign cout = c[32];
endmodule
