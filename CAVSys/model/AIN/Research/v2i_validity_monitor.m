 function [is_valid, delta_t, sigma_pred_sq, t_change_ds_out] = V2I_Validity_Monitor(msg_time, sigma_base_sq, beta, t_change_ds_raw)
      % V2I_VALIDITY_MONITOR  Detect V2I communication drops and quantify uncertainty
      %
      % INPUTS:
      %   msg_time        : Timestamp from the UDP packet
      %   sigma_base_sq   : Base variance (constant)
      %   beta            : Uncertainty growth rate (constant)
      %   t_change_ds_raw : Raw time-to-next-phase-change (deciseconds) from V2I
      %
      % OUTPUTS:
      %   is_valid        : true if V2I message is fresh
      %   delta_t         : seconds since last valid V2I update
      %   sigma_pred_sq   : predicted variance (grows during V2I loss)
      %   t_change_ds_out : pass-through of raw t_change_ds when valid, held value when invalid

      persistent prev_time last_valid_time t_change_ds_held

      % 1. Initialization
      if isempty(prev_time)
          prev_time = msg_time;
          last_valid_time = 0;
          t_change_ds_held = 0;
      end

      % 2. Guard against time resets (e.g. scenario switch)
      if msg_time < prev_time - 1
          prev_time = msg_time - 1;
      end

      % 3. Validity check: has the message timestamp updated?
      if msg_time > prev_time
          is_valid = true;
          last_valid_time = 0;
          t_change_ds_held = t_change_ds_raw;   % Latch latest valid value
      else
          is_valid = false;
          last_valid_time = last_valid_time + 0.1;
      end

      prev_time = msg_time;

      % 4. Outputs
      delta_t = last_valid_time;
      t_change_ds_out = t_change_ds_held;

      % 5. Uncertainty grows linearly during V2I loss
      if is_valid
          sigma_pred_sq = sigma_base_sq;
      else
          sigma_pred_sq = sigma_base_sq * (1 + beta * last_valid_time);
      end
  end
