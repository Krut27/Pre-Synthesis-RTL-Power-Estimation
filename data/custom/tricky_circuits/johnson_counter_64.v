module johnson_counter_64 (
    input  wire        clk,
    input  wire        rst_n,
    output wire [63:0] q
);
    reg [63:0] r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            r <= 64'd0;
        else
            r <= {r[62:0], ~r[63]};
    end
    assign q = r;
endmodule
