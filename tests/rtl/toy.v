module t(input clk, input rst_n, input [7:0] a, b, input s, output reg [8:0] q);
  wire [8:0] sum = a + b;
  wire [7:0] m = s ? a : (b << 1);
  always @(posedge clk or negedge rst_n)
    if (!rst_n) q <= 0; else q <= sum ^ {1'b0,m};
endmodule
