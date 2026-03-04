package com.truthguard;

import java.text.DecimalFormat;

public class PredictionSummary {
    public static void main(String[] args) {
        if (args.length < 2) {
            System.out.println("Usage: java com.truthguard.PredictionSummary <real_prob> <fake_prob>");
            return;
        }

        try {
            double real = Double.parseDouble(args[0]);
            double fake = Double.parseDouble(args[1]);

            String verdict = fake >= real ? "Fake" : "Real";
            double confidence = Math.max(real, fake);

            String risk;
            if (confidence >= 90.0) {
                risk = "CRITICAL";
            } else if (confidence >= 75.0) {
                risk = "HIGH";
            } else if (confidence >= 60.0) {
                risk = "MEDIUM";
            } else {
                risk = "LOW";
            }

            DecimalFormat df = new DecimalFormat("0.00");
            String json = "{"
                + "\"verdict\":\"" + verdict + "\"," 
                + "\"confidence\":" + df.format(confidence) + ","
                + "\"risk_level\":\"" + risk + "\""
                + "}";

            System.out.println(json);
        } catch (NumberFormatException exception) {
            System.out.println("Invalid numeric input. Example: java com.truthguard.PredictionSummary 62.34 37.66");
        }
    }
}
