#The Micropython code for driving the hard disk is currently a mess, needs a lot more code and refining.

import time
from machine import Pin,PWM

# Initialize PWM on GP15 connected to the transistor Gate/Base
motor = PWM(Pin(15))
# For highened control and rpm manuevering.
motor.freq(2000)

def set_speed(percent):
  percent = max(0, min(100, percent))  # Clamp safely between 0 and 100
  duty = int((percent / 100) * 65536)
  motor.duty_u16(duty)

#P: the main function to complete the 
def motor_run(
    if low_speed == 1:
    
      set_speed(speed)
      time.sleep(0.5)

    # Hold full speed, forever until the numbered interrupt.
    time.sleep(2)
)

def motor_dryrun(
  for i in range(1, 4):  # i = 1, 2, 3
    set_speed(33 * i)  # Sets 33%, then 66%, then 99%
    time.sleep(0.25)  # Give the motor time to] spin at each step
)
def initialization (
    print("Initializing")
    led = Pin('LED', Pin.OUT)  
    led.toggle()
    sleep(0.5)
    led.toggle()
    motor_dryrun()   
)
def soft_error_handling(
    while True:
        if <a non-critical value doesnt match the motor output in under 5 seconds>:
            print("Warning, Output lag. Mirror slightly asynchronized.")
            if <specify the value and its conditional>:
                print("warn_0xW1")
            elif <specify the value and its conditional>:
                print("warn_0xW2")
            elif <specify the value and its conditional>:
                print("warn_0xW3")
            elif <specify the value and its conditional>:
                print("warn_0xW4")
            else:
                <print("error: error_handle not specified. Please ammend the code for extensive error handles.")
    
        elif <insert condition>:
            print("Fault. Review code for fucntional error.")
    
            if <specify the value and its conditional>:
                print("warn_0xF1")
            elif <specify the value and its conditional>:
                print("warn_0xF2")
            elif <specify the value and its conditional>:
                print("warn_0xF3")
            elif <specify the value and its conditional>:
                print("warn_0xF4")
            else:
                <print("error: error_handle not specified. Please ammend the code for extensive error handles.")
    )
        
def hard_interrupt (
    if <insert critical condition>:
            print("HALT. Something is seriously wrong if you are seeing this.")
        if <motor burnout risk within +-10%, define this variable and continuously check for its values>
            
    
        )
def broadcast(
    n= input("Manually input speed to fuck around and find out")
    
#Calls different speed functions and aborts on specific 
    if n == 65540:
        print("Initialized Abort")
        pwm.deinit()

    elif n == 65538:
    pass
    
    else:
    n
    
    )

# Launch broadcast() on the second core
_thread.start_new_thread(broadcast, ())

# ==============================================================================
# OPTICS & RPM REFERENCE (5,000 cSt Silicone Oil)
# Formula: f = g / (2 * omega^2)   |   Eyepieces: 30mm, 20mm, 4mm + 3x Barlow
# ==============================================================================
#
# [1] APERTURE SWEEP (100 ml Oil Budget)
# Width | Diam(cm) | RPM(f/4) | RPM(f/5) | Max RPM (Dry Center) | Min f (m)
# ------|----------|----------|----------|----------------------|----------
#  4 in |   10.2   |   33.2   |   29.7   |        130.8         |   0.03
#  5 in |   12.7   |   29.7   |   26.5   |         83.7         |   0.06
#  6 in |   15.2   |   27.1   |   24.2   |         58.1         |   0.13
#  7 in |   17.8   |   25.1   |   22.4   |         42.7         |   0.25
#  8 in |   20.3   |   23.5   |   21.0   |         32.7         |   0.42
# 10 in |   25.4   |   21.0   |   18.8   |         20.9         |   1.02
# 12 in |   30.5   |   19.2   |   17.1   |         14.5         |   2.12
#
# ------------------------------------------------------------------------------
# [2] IDEAL CONFIGS & EYEPIECE MAGNIFICATION (w/ 3x Barlow)
#
# * 4-INCH DISH (101.6 mm) -> Ideal f = 450 mm (f/4.4) @ 31.6 RPM [Range: 27.4-35.8 RPM]
#   - 30mm: 15x | 20mm: 22.5x | 30mm+3x: 45x | 20mm+3x: 67.5x | 4mm: 112.5x | 4mm+3x: 337.5x (X)
#
# * 8-INCH DISH (203.2 mm) -> Ideal f = 750 mm (f/3.7) @ 24.4 RPM [f=1000mm @ 21.2 RPM]
#   - At 750mm:  30mm: 25x   | 20mm: 37.5x | 30mm+3x: 75x  | 20mm+3x: 112.5x | 4mm: 187.5x | 4mm+3x: 562.5x (X)
#   - At 1000mm: 30mm: 33.3x | 20mm: 50x   | 30mm+3x: 100x | 20mm+3x: 150x   | 4mm: 250x   | 4mm+3x: 750x   (X)
#
# * 12-INCH DISH (304.8 mm) -> Ideal f = 1200 mm (f/3.9) @ 19.3 RPM [Needs ~200ml oil]
#   - 30mm: 40x | 20mm: 60x   | 30mm+3x: 120x | 20mm+3x: 180x   | 4mm: 300x   | 4mm+3x: 900x   (X)
#
# Note: (X) = Exceeds diffraction / stability limit; avoid visually.
# ==============================================================================

def cfourinch (
    if 4inch == True:
    duty = 0.25
#subject to test, we need
            
        )

def ceightinch (
    if 8inch == True:
    speed = 
            
        )

def main(
    while True:
    broadcast()
    
    
    )

from machine import Pin
import utime

# GPIO pins connected to your 220/330 ohm base resistors
PIN_U = 14
PIN_V = 15
PIN_W = 16

u = Pin(PIN_U, Pin.OUT, value=0)
v = Pin(PIN_V, Pin.OUT, value=0)
w = Pin(PIN_W, Pin.OUT, value=0)

# Step delays in microseconds per phase (1 full electrical cycle = 3 * delay_us)
# For a 4-pole-pair HDD motor: RPM ≈ 15,000,000 / (3 * delay_us)
START_DELAY_US  = 15000  # ~330 RPM (slow enough to lock rotor from standstill)
LOW_DELAY_US    = 6000   # ~830 RPM  (55 Hz electrical)
MEDIUM_DELAY_US = 3000   # ~1660 RPM (111 Hz electrical)
HIGH_DELAY_US   = 1500   # ~3330 RPM (222 Hz electrical)

current_delay = START_DELAY_US


def step_cycle(delay_us):
    u.value(1)
    utime.sleep_us(delay_us)
    u.value(0)

    v.value(1)
    utime.sleep_us(delay_us)
    v.value(0)

    w.value(1)
    utime.sleep_us(delay_us)
    w.value(0)


def ramp_to(target_delay_us, accel_step_us=40):
    """Smoothly accelerate or decelerate to target_delay_us without losing sync."""
    global current_delay
    while current_delay != target_delay_us:
        if current_delay > target_delay_us:
            current_delay = max(target_delay_us, current_delay - accel_step_us)
        else:
            current_delay = min(target_delay_us, current_delay + accel_step_us)
        step_cycle(current_delay)


def stop_motor():
    """Turn off all 3 transistors immediately."""
    u.value(0)
    v.value(0)
    w.value(0)


# --- 3 Speed Functions ---

def speed_low(duration_s=5):
    ramp_to(LOW_DELAY_US)
    end_time = utime.ticks_add(utime.ticks_ms(), int(duration_s * 1000))
    while utime.ticks_diff(end_time, utime.ticks_ms()) > 0:
        step_cycle(LOW_DELAY_US)


def speed_medium(duration_s=5):
    ramp_to(MEDIUM_DELAY_US)
    end_time = utime.ticks_add(utime.ticks_ms(), int(duration_s * 1000))
    while utime.ticks_diff(end_time, utime.ticks_ms()) > 0:
        step_cycle(MEDIUM_DELAY_US)


def speed_high(duration_s=5):
    ramp_to(HIGH_DELAY_US)
    end_time = utime.ticks_add(utime.ticks_ms(), int(duration_s * 1000))
    while utime.ticks_diff(end_time, utime.ticks_ms()) > 0:
        step_cycle(HIGH_DELAY_US)


# --- Example Run ---
try:
    print("Running LOW...")
    speed_low(duration_s=4)

    print("Running MEDIUM...")
    speed_medium(duration_s=4)

    print("Running HIGH...")
    speed_high(duration_s=4)

finally:
    stop_motor()
    print("Motor stopped safely.")

#_______________________________________________________________
#inspirational code for a generic PWM:
import time
from machine import PWM, Pin

# Initialize PWM on GPIO 15 (adjust pin number for your specific board)
pwm_pin = Pin(15)
pwm = PWM(pwm_pin)

# Set the PWM frequency to 1 kHz (1000 Hz)
pwm.freq(1000)

try:
  while True:
    # Fade in: increase duty cycle from 0 (0%) to 65535 (100%)
    for duty in range(0, 65536, 512):
      pwm.duty_u16(duty)
      time.sleep_ms(10)

    # Fade out: decrease duty cycle from 65535 (100%) to 0 (0%)
    for duty in range(65535, -1, -512):
      pwm.duty_u16(duty)
      time.sleep_ms(10)

except KeyboardInterrupt:
  # Clean up and turn off PWM when stopped
  pwm.deinit()
