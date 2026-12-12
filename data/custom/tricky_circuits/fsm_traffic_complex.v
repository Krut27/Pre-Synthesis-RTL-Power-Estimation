module fsm_traffic_complex (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        car_sensor_ns,
    input  wire        car_sensor_ew,
    input  wire        pedestrian_call,
    output reg  [2:0]  light_ns, // 001: Red, 010: Yellow, 100: Green
    output reg  [2:0]  light_ew
);
    localparam S_NS_GREEN  = 4'd0,
               S_NS_YELLOW = 4'd1,
               S_ALL_RED1  = 4'd2,
               S_EW_GREEN  = 4'd3,
               S_EW_YELLOW = 4'd4,
               S_ALL_RED2  = 4'd5,
               S_PED_WALK  = 4'd6,
               S_PED_CLEAR = 4'd7;

    reg [3:0] state, next_state;
    reg [7:0] timer;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_NS_GREEN;
            timer <= 8'd0;
        end else begin
            if (state != next_state)
                timer <= 8'd0;
            else
                timer <= timer + 8'd1;
            state <= next_state;
        end
    end

    always @(*) begin
        next_state = state;
        case (state)
            S_NS_GREEN:  if ((timer >= 8'd50 && car_sensor_ew) || pedestrian_call) next_state = S_NS_YELLOW;
            S_NS_YELLOW: if (timer >= 8'd10) next_state = S_ALL_RED1;
            S_ALL_RED1:  if (timer >= 8'd4)  next_state = pedestrian_call ? S_PED_WALK : S_EW_GREEN;
            S_EW_GREEN:  if (timer >= 8'd40 && car_sensor_ns) next_state = S_EW_YELLOW;
            S_EW_YELLOW: if (timer >= 8'd10) next_state = S_ALL_RED2;
            S_ALL_RED2:  if (timer >= 8'd4)  next_state = S_NS_GREEN;
            S_PED_WALK:  if (timer >= 8'd25) next_state = S_PED_CLEAR;
            S_PED_CLEAR: if (timer >= 8'd10) next_state = S_EW_GREEN;
            default:     next_state = S_NS_GREEN;
        endcase
    end

    always @(*) begin
        light_ns = 3'b001; // Red
        light_ew = 3'b001;
        case (state)
            S_NS_GREEN:  light_ns = 3'b100;
            S_NS_YELLOW: light_ns = 3'b010;
            S_EW_GREEN:  light_ew = 3'b100;
            S_EW_YELLOW: light_ew = 3'b010;
            default: begin
                light_ns = 3'b001;
                light_ew = 3'b001;
            end
        endcase
    end
endmodule
