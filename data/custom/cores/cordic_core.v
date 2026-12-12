module cordic
#(
    parameter MODE = 1, // 1: sine/cosine, 2: sinh/cosh, 3: sqrt
    parameter PIPELINE_STAGES = 5 // Number of pipeline stages
)
(
    input clk,
    input rst_n,
    input signed [31:0] operand,
    output reg signed [15:0] result_a,
    output reg signed [15:0] result_b
);

localparam PORT_WIDTH = (MODE == 3) ? 32 : 16;
localparam IN_WIDTH = 2 * PORT_WIDTH;
localparam OUT_WIDTH = PORT_WIDTH + 2;

wire signed [PORT_WIDTH-1:0] x [0:PIPELINE_STAGES];
wire signed [PORT_WIDTH-1:0] y [0:PIPELINE_STAGES];
wire signed [PORT_WIDTH-1:0] z [0:PIPELINE_STAGES];

assign x[0] = (MODE == 3) ? {16'd0, operand[31:16]} : {16'd16384, 16'd0};
assign y[0] = (MODE == 3) ? {16'd0, operand[15:0]} : operand[31:16];
assign z[0] = (MODE == 3) ? {16'd0, operand[31:16]} : operand[15:0];

genvar i;
generate
    for (i = 0; i < PIPELINE_STAGES; i = i + 1) begin : stage
        assign x[i+1] = x[i] - (y[i] >> i);
        assign y[i+1] = y[i] + (x[i] >> i);
        assign z[i+1] = z[i] - (MODE == 1 ? (1 << (13 - i)) : (MODE == 2 ? -(1 << (13 - i)) : ((z[i] >> 1) & ~(1 << (31 - i)))));
    end
endgenerate

always @(posedge clk) begin
    if (!rst_n) begin
        result_a <= 0;
        result_b <= 0;
    end else begin
        case (MODE)
            1: begin
                result_a <= y[PIPELINE_STAGES] >> 2;
                result_b <= x[PIPELINE_STAGES] >> 2;
            end
            2: begin
                result_a <= y[PIPELINE_STAGES] >> 2;
                result_b <= x[PIPELINE_STAGES] >> 2;
            end
            3: begin
                result_a <= x[PIPELINE_STAGES] >> 2;
                result_b <= 0;
            end
        endcase
    end
end

endmodule