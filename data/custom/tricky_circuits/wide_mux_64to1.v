module wide_mux_64to1 (
    input  wire [63:0] in_data,
    input  wire [5:0]  sel,
    output wire        out_bit
);
    assign out_bit = in_data[sel];
endmodule
