/*  宿主端交叉验证：让**真实的** dvc_manifold.cpp 去解 PC 侧协议库编出来的字节流
 *
 *  做法：
 *    PC 侧（pc/protocol/proto.py，从 protocol.yaml 驱动）→ 生成字节流 + 期望值
 *    C  侧（dvc_manifold.cpp + 生成的 dvc_manifold_proto.h）→ 解字节流
 *    两者逐字段比对
 *
 *  这测的不是"我写了两遍对不对得上"，而是**两套独立实现**对不对得上 ——
 *  真正容易翻车的地方（打包对齐、字节序、字段顺序、CRC 参数）。
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "2_Device/Manifold/dvc_manifold.h"

/* ─────────────────────────── HAL / UART 桩 ─────────────────────────── */

UART_HandleTypeDef huart3_stub;

USART_TypeDef g_usart1, g_usart2, g_usart3, g_uart4, g_uart5, g_usart6;

Struct_UART_Manage_Object UART1_Manage_Object = {0};
Struct_UART_Manage_Object UART2_Manage_Object = {0};
Struct_UART_Manage_Object UART3_Manage_Object = {0};
Struct_UART_Manage_Object UART4_Manage_Object = {0};
Struct_UART_Manage_Object UART5_Manage_Object = {0};
Struct_UART_Manage_Object UART6_Manage_Object = {0};

static uint32_t g_tick = 0;
static std::vector<uint8_t> g_tx;
static int g_tx_count = 0;

uint32_t HAL_GetTick(void)
{
    return g_tick;
}

HAL_StatusTypeDef HAL_UART_Transmit_DMA(UART_HandleTypeDef *huart, uint8_t *data, uint16_t len)
{
    (void)huart;
    g_tx.assign(data, data + len);
    g_tx_count++;
    return HAL_OK;
}

HAL_UART_StateTypeDef HAL_UART_GetState(UART_HandleTypeDef *huart)
{
    return huart->gState;
}

/* CMSIS 关中断原语：真机上是真关中断，宿主端单线程，空操作即可 */
uint32_t __get_PRIMASK(void)
{
    return 0U;
}

void __disable_irq(void)
{
}

void __enable_irq(void)
{
}

/* drv_uart.cpp 里那两个函数，这里自己实现（测试里不碰真串口） */
uint8_t UART_Send_Data(UART_HandleTypeDef *huart, uint8_t *Data, uint16_t Length)
{
    return (uint8_t)HAL_UART_Transmit_DMA(huart, Data, Length);
}

void UART_Reinit(UART_HandleTypeDef *huart)
{
    (void)huart;
}

/* 真 drv_uart.cpp 里的 UART_Init 会把 handler 挂到对应的 Manage_Object 上，
 * 这里照做 —— 少了这一步，Class_Manifold 就找不到 UART，发不出去 */
void UART_Init(UART_HandleTypeDef *huart, UART_Call_Back cb, uint16_t len)
{
    Struct_UART_Manage_Object *obj = nullptr;
    if (huart->Instance == USART1) obj = &UART1_Manage_Object;
    else if (huart->Instance == USART2) obj = &UART2_Manage_Object;
    else if (huart->Instance == USART3) obj = &UART3_Manage_Object;
    else if (huart->Instance == UART4) obj = &UART4_Manage_Object;
    else if (huart->Instance == UART5) obj = &UART5_Manage_Object;
    else if (huart->Instance == USART6) obj = &UART6_Manage_Object;
    if (obj)
    {
        obj->UART_Handler = huart;
        obj->Callback_Function = cb;
        obj->Rx_Buffer_Length = len;
    }
}

/* ─────────────────────────── 测试主体 ─────────────────────────── */

static std::vector<uint8_t> read_file(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp)
    {
        fprintf(stderr, "打不开 %s\n", path);
        exit(2);
    }
    std::vector<uint8_t> buf;
    uint8_t chunk[4096];
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), fp)) > 0)
    {
        buf.insert(buf.end(), chunk, chunk + n);
    }
    fclose(fp);
    return buf;
}

static void hexdump(const std::vector<uint8_t> &v, const char *label)
{
    printf("%s ", label);
    for (size_t i = 0; i < v.size(); i++)
    {
        printf("%02X", v[i]);
    }
    printf("\n");
}

int main(int argc, char **argv)
{
    const char *stream_path = (argc > 1) ? argv[1] : "test_stream.bin";

    /* ① CRC 标准校验值 —— 写代码前先验这个 */
    uint16_t crc = rm_proto_crc16((const uint8_t *)"123456789", 9);
    printf("CRC_STD %04X\n", crc);

    /* ② 收 */
    std::vector<uint8_t> stream = read_file(stream_path);

    huart3_stub.Instance = USART3;
    huart3_stub.gState = HAL_UART_STATE_READY;

    /* 真机上的顺序是：UART_Init(&huart3, cb, len) 先（它挂 handler 并起 DMA），
     * 然后 robot.Init() → Manifold.Init(&huart3)。这里照抄，
     * 少了 UART_Init 这一步，Class_Manifold 就找不到 UART，一帧也发不出去。 */
    UART_Init(&huart3_stub, nullptr, 256);

    Class_Manifold manifold;
    manifold.Init(&huart3_stub);

    /* 用各种不规则的块喂进去，模拟 UART 空闲中断的切分
     * （真实链路里一帧会被拆成好几段，这是最容易出 bug 的地方） */
    size_t pos = 0;
    size_t chunk = 1;
    while (pos < stream.size())
    {
        size_t take = chunk;
        if (pos + take > stream.size())
        {
            take = stream.size() - pos;
        }
        manifold.UART_RxCpltCallback(&stream[pos], (uint16_t)take);
        pos += take;
        chunk = (chunk * 3 + 1) % 23 + 1;   // 1,4,13,17,7,22,... 抖动
    }

    printf("RX_FRAMES %u\n", manifold.Get_Rx_Frame_Count());
    printf("CRC_ERRORS %u\n", manifold.Get_Crc_Error_Count());
    printf("RESYNCS %u\n", manifold.Get_Resync_Count());
    printf("LOST_FRAMES %u\n", manifold.Get_Lost_Frame_Count());
    /* 走一次 1 秒在线检测（真机上由 TIM_1000ms 定时器调） */
    manifold.TIM_1000ms_Alive_PeriodElapsedCallback();
    printf("STATUS %d\n", (int)manifold.Get_Status());

    /* cmd 1 的字段 */
    printf("V_YAW %.9g\n", (double)manifold.Get_Vision_Yaw_Command());
    printf("V_PITCH %.9g\n", (double)manifold.Get_Vision_Pitch_Command());
    printf("V_YAWRATE %.9g\n", (double)manifold.Get_Vision_Yaw_Rate_Command());
    printf("V_PITCHRATE %.9g\n", (double)manifold.Get_Vision_Pitch_Rate_Command());
    printf("V_DIST %.9g\n", (double)manifold.Get_Vision_Target_Distance());
    printf("V_OMEGA %.9g\n", (double)manifold.Get_Vision_Target_Omega());
    printf("V_VALID %u\n", manifold.Get_Vision_Target_Valid());
    printf("V_MODE %u\n", manifold.Get_Vision_Mode());
    printf("V_TARGET_ID %u\n", manifold.Get_Vision_Target_ID());
    printf("V_FLAGS %u\n", manifold.Get_Vision_Target_Flags());
    printf("V_SEQ %u\n", manifold.Get_Vision_Seq());
    printf("V_TS %u\n", manifold.Get_Vision_Timestamp());

    /* cmd 3 的字段 */
    printf("A_VALID %u\n", manifold.Get_Assist_Valid());
    printf("A_TARGET_ID %u\n", manifold.Get_Assist_Target_ID());
    printf("A_DIST %.9g\n", (double)manifold.Get_Assist_Distance());
    printf("A_AIM_X %.9g\n", (double)manifold.Get_Assist_Aim_Px_X());
    printf("A_AIM_Y %.9g\n", (double)manifold.Get_Assist_Aim_Px_Y());
    printf("A_DROP_X %.9g\n", (double)manifold.Get_Assist_Drop_Px_X());
    printf("A_DROP_Y %.9g\n", (double)manifold.Get_Assist_Drop_Px_Y());
    printf("A_TGT_X %.9g\n", (double)manifold.Get_Assist_Target_Px_X());
    printf("A_TGT_Y %.9g\n", (double)manifold.Get_Assist_Target_Px_Y());
    printf("A_IMG_W %u\n", manifold.Get_Assist_Image_Width());
    printf("A_IMG_H %u\n", manifold.Get_Assist_Image_Height());
    printf("A_FLIGHT %.9g\n", (double)manifold.Get_Assist_Flight_Time());
    printf("A_YAW %.9g\n", (double)manifold.Get_Assist_Yaw());
    printf("A_PITCH %.9g\n", (double)manifold.Get_Assist_Pitch());
    printf("A_PX_FRAME %u\n", manifold.Get_Assist_Px_Frame());
    printf("A_SEQ %u\n", manifold.Get_Assist_Seq());

    /* ③ 发送频率：虚拟 1 秒、每 1 ms 调一次（真机主循环就是这么调的），
     *      默认周期 20 ms → 应该正好发 50 帧。
     *      这里验的是"累加式节流"有没有写对 —— 写成 now + 周期会掉到 48 Hz。
     *      必须放在单帧测试之前：节流状态是从 0 起步的。 */
    g_tick = 1000;
    g_tx_count = 0;
    for (int i = 0; i < 1000; i++)
    {
        g_tick = 1000 + (uint32_t)i;
        manifold.TIM_10ms_Send_PeriodElapsedCallback();
    }
    printf("TX_RATE_1S %d\n", g_tx_count);

    /* ④ 发一帧 cmd 2，和 PC 侧编码器逐字节比 */
    manifold.Set_Bullet_Speed(15.5f);
    manifold.Set_Heat(42.25f);
    manifold.Set_Dial_Ready(1);
    manifold.Set_Mode(2);
    manifold.Set_Enemy_HP(600);
    manifold.Set_Shoot_Count(1234);
    manifold.Set_Gun_Yaw(12.5f);
    manifold.Set_Gun_Pitch(-3.25f);
    // VER 3 新增：相机自运动补偿 + 摩擦轮转速
    manifold.Set_Chassis_Yaw_Rate(90.0f);
    manifold.Set_Chassis_Velocity_X(1.5f);
    manifold.Set_Chassis_Velocity_Y(-0.5f);
    manifold.Set_Chassis_Velocity_Z(3.0f);
    manifold.Set_Friction_Omega(700.0f);
    g_tick = 600000;
    g_tx_count = 0;
    manifold.TIM_10ms_Send_PeriodElapsedCallback();
    printf("TX_FRAMES %d\n", g_tx_count);
    hexdump(g_tx, "TX_HEX");

    /* ⑤ 缓冲溢出：一次喂进超过内部缓冲容量的数据。
     *    驱动那边正常不会发生（DMA 缓冲只有 256 字节），
     *    但这里要保证：不会崩、不会写飞、之后还能继续正常收帧。 */
    {
        std::vector<uint8_t> huge(600, 0x5A);
        manifold.UART_RxCpltCallback(huge.data(), (uint16_t)600);

        Struct_RM_VisionToEc v;
        memset(&v, 0, sizeof(v));
        v.yaw_deg = 7.5f;
        v.pitch_deg = -1.25f;
        v.valid = 1;
        v.seq = 200;
        v.ts_ms = 999;
        uint8_t frame[128];
        uint16_t n = rm_proto_encode(RM_CMD_VISION_TO_EC, RM_VER_VISION_TO_EC,
                                     (const uint8_t *)&v, (uint16_t)sizeof(v),
                                     frame, sizeof(frame));
        manifold.UART_RxCpltCallback(frame, n);
        printf("OVERFLOW_SEQ %u\n", manifold.Get_Vision_Seq());
        printf("OVERFLOW_YAW %.9g\n", (double)manifold.Get_Vision_Yaw_Command());
    }

    /* ⑥ 载荷长度不符：发一个"字段不全"的 cmd1（只给 20 字节载荷）。
     *    必须整帧丢掉并计数 —— 不能把缺字段的载荷当完整帧解，
     *    那样后面所有字段都是错位的，比丢帧危险得多。
     *    （CRC 是按实际字节算的，所以长度不对时 CRC 照样能通过，只能靠长度检查兜。） */
    {
        uint8_t short_payload[20];
        memset(short_payload, 0x11, sizeof(short_payload));
        uint8_t frame[64];
        uint16_t n = rm_proto_encode(RM_CMD_VISION_TO_EC, RM_VER_VISION_TO_EC,
                                     short_payload, (uint16_t)sizeof(short_payload),
                                     frame, sizeof(frame));
        uint16_t seq_before = manifold.Get_Vision_Seq();
        manifold.UART_RxCpltCallback(frame, n);
        printf("SHORT_ACCEPTED %d\n", (manifold.Get_Vision_Seq() != seq_before) ? 1 : 0);
        printf("LENGTH_MISMATCH %u\n", manifold.Get_Length_Mismatch_Count());
    }

    return 0;
}
