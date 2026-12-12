module onehot_decoder_6to64 (
    input  wire [5:0]  in_code,
    input  wire        en,
    output wire [63:0] out_onehot
);
    genvar i;
    generate
        for (i = 0; i < 64; i = i + 1) begin : dec
            assign out_onehot[i] = en && (in_code == i);
        end
    endgenerate
endmodule
