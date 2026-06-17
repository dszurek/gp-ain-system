import csv
import random
import sys

input_file = 'ain_logs.csv'
output_file = 'ain_logs_noisy.csv'

# Column indices (0-based) to be corrupted
# Indices from trace_values (line 29 in CSV)
# 5,6,7: current_phase_1,2,3
# 8,9,10: intersection_distance_m_1,2,3
# 19: message_time (sim_time in MSG1)
# 20,21,22: time_next_phase_ds_1,2,3
PHASE_COLS = [5, 6, 7]
DIST_COLS = [8, 9, 10]
MSG_TIME_COLS = [19]
TIME_NEXT_COLS = [20, 21, 22]
ALL_CORRUPTIBLE = PHASE_COLS + DIST_COLS + MSG_TIME_COLS + TIME_NEXT_COLS

# Noise presets matching ain_intersection_simulation.py
PRESETS = {
    'Low':    {'dist_sig': 0.5,  'time_sig': 0.1, 'phase_err': 0.01, 'drop_rate': 0.03, 'stale_rate': 0.02, 'drop_len': (2, 6),   'stale_len': (3, 10)},
    'Medium': {'dist_sig': 2.0,  'time_sig': 0.5, 'phase_err': 0.05, 'drop_rate': 0.05, 'stale_rate': 0.03, 'drop_len': (3, 10),  'stale_len': (5, 15)},
    'High':   {'dist_sig': 5.0,  'time_sig': 1.5, 'phase_err': 0.15, 'drop_rate': 0.10, 'stale_rate': 0.05, 'drop_len': (5, 15),  'stale_len': (8, 20)},
}

# Select preset: pass as CLI arg or default to Medium
NOISE_PRESET = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in PRESETS else 'Medium'
VALID_PHASES = [3, 6, 8]

def add_noise(val, sigma):
    try:
        fval = float(val)
        if fval >= 500:
            return val
        return str(fval + random.gauss(0, sigma))
    except (ValueError, TypeError):
        return val

def process():
    preset = PRESETS[NOISE_PRESET]
    print(f"Corrupting with '{NOISE_PRESET}' preset: {preset}")

    f_in = open(input_file, 'r', newline='')
    f_out = open(output_file, 'w', newline='')

    try:
        reader = csv.reader(f_in)
        writer = csv.writer(f_out)

        # Read header (first 28 lines)
        for i in range(28):
            row = next(reader)
            writer.writerow(row)

        last_values = {}
        held_duration = 0
        is_dropping = False
        drop_duration = 0

        for row in reader:
            if not row or len(row) < max(ALL_CORRUPTIBLE) + 1:
                writer.writerow(row)
                continue

            if row[0] not in ('trace_values', ''):
                writer.writerow(row)
                continue

            # Chance to start a drop (packet loss)
            if not is_dropping and random.random() < preset['drop_rate']:
                is_dropping = True
                drop_duration = random.randint(*preset['drop_len'])

            # Chance to start a hold (stale data)
            is_holding = False
            if held_duration > 0:
                is_holding = True
                held_duration -= 1
            elif random.random() < preset['stale_rate']:
                is_holding = True
                held_duration = random.randint(*preset['stale_len'])

            new_row = list(row)

            if is_dropping:
                # Set corrupted columns to empty (simulating drop)
                for idx in ALL_CORRUPTIBLE:
                    new_row[idx] = ''
                drop_duration -= 1
                if drop_duration <= 0:
                    is_dropping = False
            else:
                # Process each corruptible column
                for idx in ALL_CORRUPTIBLE:
                    val = row[idx]

                    if is_holding and idx in last_values:
                        val = last_values[idx]
                    else:
                        # Add noise to continuous values
                        if idx in DIST_COLS:
                            val = add_noise(val, preset['dist_sig'])
                        elif idx in TIME_NEXT_COLS or idx in MSG_TIME_COLS:
                            val = add_noise(val, preset['time_sig'])

                        # Phase misreporting (wrong phase value)
                        if idx in PHASE_COLS and random.random() < preset['phase_err']:
                            try:
                                current = int(float(val))
                                wrong = [p for p in VALID_PHASES if p != current]
                                val = str(random.choice(wrong))
                            except (ValueError, TypeError):
                                pass

                    new_row[idx] = val
                    last_values[idx] = val

            writer.writerow(new_row)
    finally:
        f_in.close()
        f_out.close()

    print(f"Done. Output: {output_file}")

if __name__ == '__main__':
    process()
