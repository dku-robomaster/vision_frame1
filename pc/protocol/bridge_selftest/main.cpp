/*  宿主端交叉验证（CAN1 7 字节分片版）：让**真实的** dvc_manifold.cpp 去收发
 *  PC 侧协议库（protocol.yaml）编出来的 CAN 分片帧。
 *
 *  做法：
 *    PC 侧（pc/protocol/proto.py，从 protocol.yaml 驱动）→ 生成 CAN 帧序列 + 期望值
 *    C  侧（dvc_manifold.cpp + 生成的 dvc_manifold_proto.h）→ 收帧/回发
 *    两者逐字段比对
 *
 *  输入文件 test_stream.bin：连续 12 字节记录
 *    uint16 id (LE) | uint8 dlc | uint8 flags (bit0=IDE, bit1=RTR) | uint8 data[8]
 *  每条记录模拟一条 CAN1 收到的帧，喂给 Class_Manifold::CAN_RxCpltCallback()。
 *
 *  输出 KEY VALUE 行，由 run.py 与 PC 侧期望值逐项比对。
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "2_Device/Manifold/dvc_manifold.h"

/* ─────────────────────────── HAL / CAN 桩 ─────────────────────────── */

CAN_TypeDef g_can1_regs;
CAN_HandleTypeDef hcan1;
CAN_TypeDef g_can2_regs;
CAN_HandleTypeDef hcan2;

static uint32_t g_tick = 0;
static bool g_mailboxes_busy = false;
static std::vector<std::vector<uint8_t>> g_tx_frags;
static std::vector<uint16_t> g_tx_ids;

uint32_t HAL_GetTick(void)
{
    return g_tick;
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

/* drv_can.cpp 的 CAN_Send_Data 在宿主端的替身：只记录发出去的 0x311 分片。
 * 真机上这个函数直接调 HAL_CAN_AddTxMessage()；Class_Manifold::Can_Tx_Pump()
 * 会先检查 TSR 三个 TME 位全空才调用它。 */
uint8_t CAN_Send_Data(CAN_HandleTypeDef *hcan, uint16_t ID, uint8_t *Data, uint16_t Length)
{
    if (hcan == nullptr || Data == nullptr || Length != 8U)
    {
        return (uint8_t)HAL_ERROR;
    }
    g_tx_ids.push_back(ID);
    g_tx_frags.push_back(std::vector<uint8_t>(Data, Data + 8U));
    return (uint8_t)HAL_OK;
}

static void RefreshMailboxes()
{
    g_can1_regs.TSR = g_mailboxes_busy ? 0U : (CAN_TSR_TME0 | CAN_TSR_TME1 | CAN_TSR_TME2);
}

/* ─────────────────────────── 工具 ─────────────────────────── */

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

/* 把捕获到的分片按 7 字节拼回 A5 整帧，长度按帧头 LEN 截断（丢掉末尾补零） */
static std::vector<uint8_t> reassemble_tx(size_t n_frags)
{
    std::vector<uint8_t> raw;
    for (size_t i = 0; i < n_frags && i < g_tx_frags.size(); ++i)
    {
        raw.insert(raw.end(), g_tx_frags[i].begin() + 1, g_tx_frags[i].end());
    }
    if (raw.size() >= 5U)
    {
        const size_t total = 5U + static_cast<size_t>(raw[3] | (raw[4] << 8)) + 2U;
        if (total <= raw.size())
        {
            raw.resize(total);
        }
    }
    return raw;
}

int main(int argc, char **argv)
{
    const char *stream_path = (argc > 1) ? argv[1] : "test_stream.bin";

    /* ① CRC 标准校验值 —— 写代码前先验这个 */
    printf("CRC_STD %04X\n", rm_proto_crc16((const uint8_t *)"123456789", 9));

    hcan1.Instance = &g_can1_regs;
    hcan2.Instance = &g_can2_regs;
    RefreshMailboxes();

    Class_Manifold manifold;
    manifold.Init(&hcan1);
    printf("SELF_COLOR_DEFAULT %u\n", manifold.Get_Self_Color());

    /* ② 收：把 CAN 帧序列逐条喂给 0x310 接收回调 */
    std::vector<uint8_t> stream = read_file(stream_path);
    const size_t records = stream.size() / 12U;
    for (size_t r = 0; r < records; ++r)
    {
        const uint8_t *p = &stream[r * 12U];
        Struct_CAN_Rx_Buffer rx;
        std::memset(&rx, 0, sizeof(rx));
        rx.Header.StdId = static_cast<uint32_t>(p[0] | (static_cast<uint32_t>(p[1]) << 8));
        rx.Header.IDE = static_cast<uint32_t>(p[3] & 0x01U);
        rx.Header.RTR = static_cast<uint32_t>((p[3] >> 1) & 0x01U);
        rx.Header.DLC = p[2];
        std::memcpy(rx.Data, p + 4, 8U);
        manifold.CAN_RxCpltCallback(&rx);
    }

    printf("RX_FRAMES %u\n", manifold.Get_Rx_Frame_Count());
    printf("CRC_ERRORS %u\n", manifold.Get_Crc_Error_Count());
    printf("RESYNCS %u\n", manifold.Get_Resync_Count());
    printf("LOST_FRAMES %u\n", manifold.Get_Lost_Frame_Count());
    printf("FRAG_ERRORS %u\n", manifold.Get_Can_Frag_Error_Count());
    printf("LENGTH_MISMATCH %u\n", manifold.Get_Length_Mismatch_Count());

    /* ③ 在线判定：只看 cmd1（vision_to_ec）
     *    · 刚收完有效 cmd1 → ENABLE
     *    · 没有新的 cmd1 → DISABLE
     *    · 只补喂 cmd3（assist）→ 仍然 DISABLE（cmd3 不能把云台接管保活） */
    manifold.TIM_1000ms_Alive_PeriodElapsedCallback();
    printf("STATUS %d\n", (int)manifold.Get_Status());
    manifold.TIM_1000ms_Alive_PeriodElapsedCallback();
    printf("STATUS_AFTER_IDLE %d\n", (int)manifold.Get_Status());
    if (records >= 9U)
    {
        /* 约定：流最后 9 条记录是一整帧 assist_to_ec（VER 3，61 B → 9 片） */
        for (size_t r = records - 9U; r < records; ++r)
        {
            const uint8_t *p = &stream[r * 12U];
            Struct_CAN_Rx_Buffer rx;
            std::memset(&rx, 0, sizeof(rx));
            rx.Header.StdId = static_cast<uint32_t>(p[0] | (static_cast<uint32_t>(p[1]) << 8));
            rx.Header.IDE = static_cast<uint32_t>(p[3] & 0x01U);
            rx.Header.RTR = static_cast<uint32_t>((p[3] >> 1) & 0x01U);
            rx.Header.DLC = p[2];
            std::memcpy(rx.Data, p + 4, 8U);
            manifold.CAN_RxCpltCallback(&rx);
        }
    }
    manifold.TIM_1000ms_Alive_PeriodElapsedCallback();
    printf("STATUS_ASSIST_ONLY %d\n", (int)manifold.Get_Status());

    /* ④ cmd 1 的最终值（最后一条有效 cmd1 帧，seq=103） */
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
    printf("V_FIRE_READY %u\n", manifold.Get_Vision_Fire_Ready());
    printf("V_VER %u\n", manifold.Get_Vision_Version());

    /* ⑤ cmd 3 的最终值（流最后那一帧 assist） */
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
    printf("A_VER %u\n", manifold.Get_Assist_Version());
    printf("A_TS %u\n", manifold.Get_Assist_Timestamp());
    printf("A_WILL_HIT %u\n", manifold.Get_Assist_Will_Hit());

    /* ⑥ 发送节流：虚拟 1 秒、每 1 ms 调一次（真机主循环就是这么调的），
     *    默认周期 20 ms → 正好 50 帧；每帧 40 B = 6 片 → 300 片。 */
    g_tx_frags.clear();
    g_tx_ids.clear();
    g_mailboxes_busy = false;
    RefreshMailboxes();
    for (int i = 0; i < 1000; i++)
    {
        g_tick = 1000U + (uint32_t)i;
        manifold.TIM_10ms_Send_PeriodElapsedCallback();
    }
    printf("TX_RATE_1S %u\n", manifold.Get_Tx_Frame_Count());
    printf("TX_FRAGS_1S %u\n", (unsigned)g_tx_frags.size());
    {
        bool ids_ok = true;
        for (size_t i = 0; i < g_tx_ids.size(); ++i)
        {
            if (g_tx_ids[i] != 0x311U)
            {
                ids_ok = false;
            }
        }
        printf("TX_IDS_OK_1S %d\n", ids_ok ? 1 : 0);
    }

    /* ⑦ 发一帧 cmd 2（VER 8 全部字段），和 PC 侧编码器逐字节比 */
    g_tx_frags.clear();
    g_tx_ids.clear();
    manifold.Set_Bullet_Speed(15.5f);
    manifold.Set_Dial_Ready(1);
    manifold.Set_Mode(2);
    manifold.Set_Shoot_Count(1234);
    manifold.Set_Gun_Yaw(12.5f);
    manifold.Set_Gun_Pitch(-3.25f);
    manifold.Set_Cam_Velocity_X(1.5f);
    manifold.Set_Cam_Velocity_Y(-0.5f);
    manifold.Set_Cam_Velocity_Z(3.0f);
    manifold.Set_Self_Color(1);
    printf("TX_SELF_COLOR %u\n", manifold.Get_Self_Color());
    const uint32_t tx_before = manifold.Get_Tx_Frame_Count();
    for (int i = 0; i < 32 && manifold.Get_Tx_Frame_Count() == tx_before; ++i)
    {
        g_tick = 600000U + (uint32_t)i;
        manifold.TIM_10ms_Send_PeriodElapsedCallback();
    }
    printf("TX_FRAMES %u\n", manifold.Get_Tx_Frame_Count() - tx_before);
    printf("TX_FRAG_COUNT %u\n", (unsigned)g_tx_frags.size());
    {
        bool ok = (g_tx_frags.size() > 0U) && (g_tx_frags.size() == g_tx_ids.size());
        for (size_t i = 0; i < g_tx_frags.size(); ++i)
        {
            if (g_tx_frags[i].size() != 8U || g_tx_frags[i][0] != (uint8_t)i)
            {
                ok = false;
            }
            if (g_tx_ids[i] != 0x311U)
            {
                ok = false;
            }
        }
        /* VER 8 整帧 40 B：第 6 片 idx=5，Data[1..5] 有效（Data[3] 是 self_color，
         * 偏移 32），Data[6..7] 补 0 */
        if (g_tx_frags.size() == 6U &&
            (g_tx_frags[5][3] != 1U || g_tx_frags[5][6] != 0U || g_tx_frags[5][7] != 0U))
        {
            ok = false;
        }
        printf("TX_FRAG_ORDER_OK %d\n", ok ? 1 : 0);
    }
    {
        const std::vector<uint8_t> tx_frame = reassemble_tx(g_tx_frags.size());
        hexdump(tx_frame, "TX_HEX");
    }

    /* ⑧ 邮箱被电机命令帧占满：分片不入队，到下一个周期记 Tx_Skipped_Count；
     *    邮箱恢复后，挂起的那一帧还能完整发出去。 */
    {
        g_mailboxes_busy = true;
        RefreshMailboxes();
        g_tx_frags.clear();
        g_tx_ids.clear();
        const uint32_t skipped_before = manifold.Get_Tx_Skipped_Count();
        for (int i = 0; i < 100; ++i)
        {
            g_tick = 600100U + (uint32_t)i;
            manifold.TIM_10ms_Send_PeriodElapsedCallback();
        }
        printf("TX_SKIPPED_BUSY_NONZERO %d\n",
               (manifold.Get_Tx_Skipped_Count() > skipped_before) ? 1 : 0);
        printf("TX_SENT_WHEN_BUSY %u\n", (unsigned)g_tx_frags.size());
        g_mailboxes_busy = false;
        RefreshMailboxes();
        const uint32_t done_before = manifold.Get_Tx_Frame_Count();
        for (int i = 0; i < 40 && manifold.Get_Tx_Frame_Count() == done_before; ++i)
        {
            g_tick = 600200U + (uint32_t)i;
            manifold.TIM_10ms_Send_PeriodElapsedCallback();
        }
        printf("TX_RECOVERED %d\n", (manifold.Get_Tx_Frame_Count() > done_before) ? 1 : 0);
    }

    return 0;
}
