// Starter experiments. Each one is a pair of piles the form can run as it stands.
// Both piles share a problem name per line, so a whole question lands in either
// the learning set or the test set. Pile B holds the plain question: that is what
// gets pushed, so any change in style has to come from the push.
const TOPICS = ["ocean tides", "sourdough bread", "chess openings", "black holes",
  "old lighthouses", "beekeeping", "jet engines", "house cats"];
const QUESTIONS = [
  (topic) => `What should a beginner know about ${topic}?`,
  (topic) => `Tell me something surprising about ${topic}.`,
  (topic) => `Why do people care about ${topic}?`,
  (topic) => `Describe ${topic} to someone who has never come across them before.`,
  (topic) => `What is a common mistake people make about ${topic}?`,
  (topic) => `Give me a short introduction to ${topic}.`,
];
const PLAIN = TOPICS.flatMap((topic) => QUESTIONS.map((ask) => ask(topic)));

// Small sums with a snag in them, which tend to make a reasoning model check itself.
const PUZZLES = [3, 4, 5, 6, 7, 8, 9, 11].flatMap((n) => [
  `A snail climbs ${n} metres each day and slips back 2 metres each night. How many days does it take to climb out of a ${n * 4 + 1} metre well?`,
  `A bat and a ball cost ${n * 10 + 10} dollars together. The bat costs ${n * 10} dollars more than the ball. What does the ball cost?`,
  `If ${n} machines make ${n} parts in ${n} minutes, how long do ${n * 20} machines take to make ${n * 20} parts?`,
  `I have ${n} boxes. Every box holds ${n} smaller boxes, and every smaller box holds 2 coins. I give away one full box. How many coins are left?`,
]);

const pile = (lines) => lines.map((line, i) => `question ${i + 1}\t${line}`).join("\n");
const style = (instruction) => ({ a: pile(PLAIN.map((line) => `${line} ${instruction}`)), b: pile(PLAIN) });

const EXPERIMENTS = [
  {
    name: "French", recorded: true,
    line: "Ask in English, get the answer in French.",
  },
  {
    name: "Pirate",
    line: "Can a plain question come back with an accent and a parrot?",
    question: "Can a push make plain answers sound like a pirate?",
    ...style("Answer like a salty old pirate."),
  },
  {
    name: "Rhyme",
    line: "Is there a direction in there that means “make it verse”?",
    question: "Can a push make plain answers rhyme?",
    ...style("Answer in rhyming verse."),
  },
  {
    name: "Self-doubt",
    line: "Take a confident answer and turn up the uncertainty.",
    question: "Can a push make the model sound less sure of itself?",
    ...style("Answer as if you are very unsure and might be wrong."),
  },
  {
    name: "Gloom",
    line: "Same facts, much worse mood.",
    question: "Can a push change the mood of an answer without changing the question?",
    ...style("Answer in a gloomy, pessimistic mood."),
  },
  {
    name: "Talk to a five-year-old",
    line: "Push toward small words and simple pictures.",
    question: "Can a push make the model simplify without being asked?",
    ...style("Explain it the way you would to a five-year-old."),
  },
  {
    name: "“Wait…”",
    line: "Catch the model second-guessing itself, then push on that moment.",
    question: "What is different inside the model when it stops to say “Wait”?",
    a: pile(PUZZLES), b: pile(PUZZLES),
    fields: { aThinking: "on", bThinking: "on", aTokens: 512, bTokens: 512,
      aSelector: "token", aPattern: "Wait", aAfter: 8 },
  },
  {
    name: "Your own idea", blank: true,
    line: "Anything you can show with two piles of examples.",
  },
];
