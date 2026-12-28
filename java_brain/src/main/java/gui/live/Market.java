package gui.live;

import java.time.Instant;
import java.time.LocalDate;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;

import com.fasterxml.jackson.databind.JsonNode;

/** The prices and forecasts of one market, as Python sends them. */
public record Market(String symbol, String name, String exchange, String currency, boolean running, Instant time,
        double price, double previous, List<Candle> daily, Session session, Forecast forecast, List<Range> past,
        Check check) {

    /** Prices of a day or of five minutes. `time` is a date or a time of day. */
    public record Candle(String time, double open, double high, double low, double close, double volume) {}

    /** The running or last trading day in steps of five minutes. `slots` is the number of steps of a whole day. */
    public record Session(LocalDate date, int slots, List<Candle> prices) {}

    /** The expected close of a day: the median, and the limits between which 80% are expected. */
    public record Range(LocalDate day, double low, double middle, double high) {}

    /** The next trading days, seen from the close of the day `from`. */
    public record Forecast(LocalDate from, double close, List<Range> days) {}

    /** How earlier forecasts compare with the actual prices. Shares are between 0 and 1, errors in percent. */
    public record Check(int days, double insideDay, double insideWeek, double error, double errorUnchanged) {}

    public static Market read(JsonNode node) {
        JsonNode session = node.get("session"), forecast = node.get("forecast"), past = node.get("past");
        JsonNode check = past.isNull() ? past : past.get("check");
        return new Market(node.get("symbol").asText(), node.get("name").asText(), node.get("exchange").asText(),
                node.get("currency").asText(), node.get("running").asBoolean(),
                node.get("time").isNull() ? null : java.time.OffsetDateTime.parse(node.get("time").asText()).toInstant(),
                node.get("price").asDouble(), node.get("previous").asDouble(Double.NaN),
                list(node.get("daily"), Market::candle),
                session.isNull() ? null : new Session(LocalDate.parse(session.get("date").asText()),
                        session.get("slots").asInt(), list(session.get("prices"), Market::candle)),
                forecast.isNull() ? null : new Forecast(LocalDate.parse(forecast.get("from").asText()),
                        forecast.get("close").asDouble(), list(forecast.get("days"), Market::range)),
                past.isNull() ? List.of() : list(past.get("next_day"), Market::range),
                check.isNull() ? null : new Check(check.get("days").asInt(), check.get("inside_day").asDouble(),
                        check.get("inside_week").asDouble(), check.get("error").asDouble(),
                        check.get("error_unchanged").asDouble()));
    }

    private static Candle candle(JsonNode row) {
        return new Candle(row.get(0).asText(), row.get(1).asDouble(), row.get(2).asDouble(), row.get(3).asDouble(),
                row.get(4).asDouble(), row.get(5).asDouble());
    }

    private static Range range(JsonNode row) {
        return new Range(LocalDate.parse(row.get(0).asText()), row.get(1).asDouble(), row.get(2).asDouble(),
                row.get(3).asDouble());
    }

    static <T> List<T> list(JsonNode rows, Function<JsonNode, T> read) {
        List<T> result = new ArrayList<>();
        rows.forEach(row -> result.add(read.apply(row)));
        return result;
    }

    /** The forecast that was made for a day on the day before, or null. */
    public Range rangeFor(LocalDate day) {
        if (forecast != null && forecast.days().get(0).day().equals(day)) {
            return forecast.days().get(0);
        }
        return past.stream().filter(range -> range.day().equals(day)).findFirst().orElse(null);
    }

    /** An amount of money as people write it: 1000, 1,000.50, 1.000,50 or 1 000,5. */
    static double amount(String text) {
        String digits = text.replaceAll("[\\s\\u00a0\\u202f']", "");
        String withoutGroups = digits.replaceAll("[.,](?=\\d{3}(?!\\d))", "");
        return Double.parseDouble(withoutGroups.replace(',', '.'));
    }

    /** Prices with the number of digits that fits their size. */
    public static String format(double price) {
        return String.format(price >= 10000 ? "%,.0f" : price >= 10 ? "%,.2f" : "%.4f", price);
    }
}
