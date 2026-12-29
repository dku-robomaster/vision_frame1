/*  宿主端测试用的 HAL 桩 —— 只为了让 dvc_manifold.cpp 能在 PC 上编译运行
 *  真机上用的是 STM32 的真 HAL，这里不碰任何真实外设。
 *
 *  ⚠ 结构要跟真 HAL 对齐：
 *    真 HAL 里 UART_HandleTypeDef::Instance 是 USART_TypeDef *（指针！），
 *    所以 `huart->Instance == USART1` 是**指针比较**，
 *    UART4/UART5 的宏也都被强转成了 USART_TypeDef *。
 *    这里照抄，否则测出来的行为和真机不一样。 */
#ifndef STM32F4xx_HAL_H_STUB
#define STM32F4xx_HAL_H_STUB

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#ifndef PI
#define PI 3.14159265358979323846f
#endif

typedef struct
{
    volatile uint32_t SR;
    volatile uint32_t DR;
} USART_TypeDef;

extern USART_TypeDef g_usart1, g_usart2, g_usart3, g_uart4, g_uart5, g_usart6;

#define USART1 (&g_usart1)
#define USART2 (&g_usart2)
#define USART3 (&g_usart3)
#define UART4  (&g_uart4)
#define UART5  (&g_uart5)
#define USART6 (&g_usart6)

typedef enum
{
    HAL_UART_STATE_RESET = 0x00,
    HAL_UART_STATE_READY = 0x20,
    HAL_UART_STATE_BUSY = 0x24,
    HAL_UART_STATE_BUSY_TX = 0x21,
    HAL_UART_STATE_BUSY_RX = 0x22
} HAL_UART_StateTypeDef;

typedef struct
{
    USART_TypeDef *Instance;
    HAL_UART_StateTypeDef gState;
    HAL_UART_StateTypeDef RxState;
} UART_HandleTypeDef;

/* ---- CAN（dvc_manifold.cpp 只用 Instance->TSR 和 Header 的 StdId/IDE/RTR/DLC）---- */
typedef struct
{
    volatile uint32_t TSR;
} CAN_TypeDef;

typedef struct
{
    uint32_t StdId;
    uint32_t ExtId;
    uint32_t IDE;
    uint32_t RTR;
    uint32_t DLC;
    uint32_t FilterMatchIndex;
} CAN_RxHeaderTypeDef;

typedef struct
{
    uint32_t StdId;
    uint32_t ExtId;
    uint32_t IDE;
    uint32_t RTR;
    uint32_t DLC;
} CAN_TxHeaderTypeDef;

typedef struct
{
    CAN_TypeDef *Instance;
} CAN_HandleTypeDef;

#ifndef CAN_TSR_TME0
#define CAN_TSR_TME0 (1UL << 26)
#define CAN_TSR_TME1 (1UL << 27)
#define CAN_TSR_TME2 (1UL << 28)
#endif

typedef enum
{
    HAL_OK = 0,
    HAL_ERROR,
    HAL_BUSY,
    HAL_TIMEOUT
} HAL_StatusTypeDef;

uint32_t HAL_GetTick(void);
HAL_StatusTypeDef HAL_UART_Transmit_DMA(UART_HandleTypeDef *huart, uint8_t *data, uint16_t len);
HAL_UART_StateTypeDef HAL_UART_GetState(UART_HandleTypeDef *huart);

/* CMSIS 的关中断原语（真机上在 cmsis_gcc.h 里）。
 * 宿主端是单线程跑测试，做成空操作就够了。 */
uint32_t __get_PRIMASK(void);
void __disable_irq(void);
void __enable_irq(void);

#endif
