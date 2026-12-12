module crossbar_switch_4x4_8bit (
    input  wire [7:0] in0, in1, in2, in3,
    input  wire [1:0] sel0, sel1, sel2, sel3,
    output reg  [7:0] out0, out1, out2, out3
);
    always @(*) begin
        case (sel0)
            2'b00: out0 = in0;
            2'b01: out0 = in1;
            2'b10: out0 = in2;
            default: out0 = in3;
        endcase
        case (sel1)
            2'b00: out1 = in0;
            2'b01: out1 = in1;
            2'b10: out1 = in2;
            default: out1 = in3;
        endcase
        case (sel2)
            2'b00: out2 = in0;
            2'b01: out2 = in1;
            2'b10: out2 = in2;
            default: out2 = in3;
        endcase
        case (sel3)
            2'b00: out3 = in0;
            2'b01: out3 = in1;
            2'b10: out3 = in2;
            default: out3 = in3;
        endcase
    end
endmodule
