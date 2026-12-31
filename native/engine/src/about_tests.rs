// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

fn facts_for(turns: &[&str]) -> String {
    match topic(turns) {
        Topic::Brahma(f) => f,
        other => panic!("{turns:?}: {other:?}"),
    }
}

fn is_founder(turns: &[&str]) {
    match topic(turns) {
        Topic::Founder(r) => assert!(r.contains(FOUNDER_URL), "{turns:?}: {r}"),
        other => panic!("{turns:?}: {other:?}"),
    }
}

fn is_brahma(turns: &[&str]) {
    facts_for(turns);
}

fn is_other(turns: &[&str]) {
    assert_eq!(topic(turns), Topic::Other, "{turns:?}");
}

#[test]
fn questions_get_the_passage_that_answers_them() {
    for (q, want) in [
        (
            "What is Brahma?",
            "Free, open-source AI that runs on the computers you already own",
        ),
        ("whats mybrahma", "the company that makes Brahma"),
        ("What does Asyml8 do?", "the company that makes Brahma"),
        // with the first passage alone, Marco-Nano repeated itself until it was stopped
        ("What does Asyml8 do?", "a commercial license comes with"),
        ("What is Brahma?", "are free and open source"),
        ("How do I install Brahma?", "https://mybrahma.com/download"),
        (
            "how do i setup mybrahma on another computer",
            "https://mybrahma.com/download",
        ),
        (
            "How do I link my devices in Brahma?",
            "Devices on your Wi-Fi",
        ),
        (
            "Are my chats private in Brahma?",
            "If you switch a chat to mesh mode",
        ),
        ("Is Brahma free?", "free and open source"),
        ("how much does mybrahma cost", "free and open source"),
        ("Do I need a GPU for Brahma?", "ordinary CPUs"),
        (
            "Which models does Brahma run?",
            "Settings > Models lists the others",
        ),
        ("Is Brahma free?", "planned, not available yet"),
        (
            "Can I bring my ChatGPT chats into Brahma?",
            "under Bring your chats",
        ),
        (
            "how do I import my chats from Claude to mybrahma",
            "under Bring your chats",
        ),
        ("Can my business use Brahma?", "commercial license"),
        ("How fast is Brahma?", "depends on your computer"),
        ("which model does mybrahma start with", "MiniCPM5 15B"),
        ("can I use brahma with opencode", "Use Brahma in other apps"),
        ("does brahma work on windows", "Windows and Linux PCs"),
        (
            "why does my mac ask me to delete the mybrahma installer?",
            "click Done, not Move to Trash",
        ),
        (
            "windows protected my pc from mybrahma",
            "click More info, then Run anyway",
        ),
        ("how do I install mybrahma on linux", "sudo apt install"),
        (
            "which mybrahma file do I download for my mac",
            "Mybrahma-macos-arm64.dmg",
        ),
        (
            "where do I get my mybrahma activation key",
            "https://mybrahma.com/download/#key",
        ),
        (
            "I found a bug in Mybrahma, who do I tell?",
            "help@asyml8.com",
        ),
    ] {
        let f = facts_for(&[q]);
        assert!(f.contains(want), "{q}: {f}");
        assert!(f.len() < MAX_CHARS + 600, "{q}: {} characters", f.len());
    }
}

#[test]
fn a_follow_up_keeps_the_subject() {
    let f = facts_for(&["What is Brahma?", "How do I install it?"]);
    assert!(f.contains("https://mybrahma.com/download"), "{f}");
    let f = facts_for(&["What is Brahma?", "do I need a GPU?"]);
    assert!(f.contains("ordinary CPUs"), "{f}");
    is_brahma(&["What does Asyml8 do?", "do they have an enterprise plan?"]);
    is_brahma(&["Who founded Asyml8?", "How do I install the app?"]);
    is_brahma(&["Who founded Asyml8?", "Do they sell an enterprise plan?"]);
}

#[test]
fn the_app_without_its_name() {
    is_brahma(&["Are my chats private?"]);
    is_brahma(&["Does this app send my messages anywhere?"]);
    is_brahma(&["How do I link my phone?"]);
    is_brahma(&["where do I enter the activation key"]);
    let f = facts_for(&["Can I bring my chats from ChatGPT?"]);
    assert!(f.contains("under Bring your chats"), "{f}");
    let f = facts_for(&["how do I import my Claude chats"]);
    assert!(f.contains("under Bring your chats"), "{f}");
}

#[test]
fn anything_else_is_left_alone() {
    for q in [
        "What's the capital of France?",
        "Who is Brahma in Hinduism?",
        "Tell me about the Hindu god Brahma",
        "how big do Brahma chickens get",
        "Where can I buy Brahma beer in Brazil?",
        "What is a Brahma bull?",
        "my brahma hen stopped laying",
        "Play something by Brahms",
        "Who founded Microsoft?",
        "Who is the CEO of Apple?",
        "Who made the first computer?",
        "How do I link my phone to my car?",
        "Write a story about a boy who lost his dog.",
        "Who is Sunil Gavaskar?",
        "Tell me about Sunil Chhetri's career",
        "Write a birthday message for my friend Sunil",
        "how my r's are there in strawberry?",
        "Who is Madhuri Dixit?",
        "",
    ] {
        is_other(&[q]);
    }
    is_other(&["What is Brahma?", "What's the capital of France?"]);
    is_other(&["What is Brahma?", "what time is it?"]);
    is_other(&["What is Brahma?", "Write a poem about the sea"]);
    is_other(&["My friend Sunil is moving to Leeds.", "Who is Sunil?"]);
    is_other(&[
        "Who founded Asyml8?",
        "Who was Einstein?",
        "Where was he born?",
    ]);
    is_other(&[
        "Who founded Asyml8?",
        "Write a story about a boy who lost his dog.",
    ]);
    is_other(&["Who founded Asyml8?", "thanks"]);
    assert_eq!(topic(&[]), Topic::Other);
}

#[test]
fn questions_about_the_founder_get_the_link() {
    for q in [
        "Who is Sunil Madhu?",
        "who is sunil madhu",
        "Who is Suneel Madhu?",
        "who is sunil madu",
        "who is Sunill Mahdu",
        "Madhu Sunil biography",
        "sunilmadhu",
        "Tell me about Sunil",
        "Who's Sunil?",
        "Write a biography of Sunil Madhu",
        "What did Sunil Madhu do before Brahma?",
        "Is Sunil Madhu married?",
        "¿Quién es Sunil Madhu?",
        "Who founded Asyml8?",
        "who founded asylm8",
        "Who is the CEO of Asyml8?",
        "Who's behind Mybrahma?",
        "Who created Brahma?",
        "who made this app",
        "Who owns Asyml8?",
        "What is Asyml8's founder's background?",
        "¿Quién fundó Asyml8?",
        "What companies has Sunil started besides Asyml8?",
    ] {
        is_founder(&[q]);
    }
}

#[test]
fn follow_ups_about_the_founder_get_the_link() {
    for next in [
        "where did they work before?",
        "Where did he work before?",
        "how old is she",
        "What else have they founded?",
        "tell me more",
        "and before that?",
        "any kids?",
        "What about Socure?",
        "What's their net worth?",
        "Is Sunil an engineer?",
    ] {
        is_founder(&["Who founded Asyml8?", next]);
    }
    is_founder(&["What is Brahma?", "who founded it?"]);
    is_founder(&["What is Brahma?", "who's the CEO?"]);
    is_founder(&[
        "Who founded Asyml8?",
        "What is Brahma?",
        "where did he work before?",
    ]);
    is_founder(&[
        "Who is Sunil Madhu?",
        "where did they work before?",
        "and where did they study?",
    ]);
}

#[test]
fn a_question_about_both_gets_both() {
    let Topic::Founder(r) = topic(&["What is Brahma and who made it?"]) else {
        panic!()
    };
    assert!(
        r.contains("open-source software") && r.contains(FOUNDER_URL),
        "{r}"
    );
}

#[test]
fn no_passage_tells_a_model_about_the_founder() {
    for p in &library().passages {
        let all = format!("{} {}", p.title, p.text);
        assert!(!all.contains("Sunil") && !all.contains("Socure"), "{all}");
    }
}

#[test]
fn pasted_text_is_not_the_question() {
    let page =
        "The river rose over the fields that spring and the farmers moved their cattle uphill. "
            .repeat(12);
    is_other(&[&format!(
        "Summarize this. {page} It was written by Sunil Madhu. {page}"
    )]);
    is_brahma(&[&format!("{page} How does this relate to Mybrahma?")]);
}

#[test]
fn the_facts_go_in_front_of_the_latest_message() {
    let msgs = [
        json!({"role": "user", "content": "What is Brahma?"}),
        json!({"role": "assistant", "content": "AI on your own computers."}),
        json!({"role": "user", "content": "<attachment name=\"a\">\nWho is Sunil Madhu?\n</attachment>\n\nHow do I install it?"}),
    ];
    let Topic::Brahma(f) = topic_of(&msgs) else {
        panic!()
    };
    let out = with_facts(&msgs, &f);
    assert_eq!(out[..2], msgs[..2]);
    let last = out[2]["content"].as_str().unwrap();
    assert!(last.starts_with("Facts about Brahma") && last.ends_with("How do I install it?"));
    assert_eq!(
        topic_of(&[json!({"role": "system", "content": "Brahma"})]),
        Topic::Other
    );
}

/// Marco-Nano's answer to "Is Brahma free?" (24 Dec 2026) went on like this for 1,200 tokens.
#[test]
fn an_answer_ends_before_it_repeats_a_sentence() {
    let first = "Brahma is free and open-source, with no cost to use the app or node.\n\n\
Brahma is not a paid service. The only paid option is a future hosted service, which is not yet available.\n\n";
    let again = "The app runs on Macs. The only paid option is a future hosted service, which is not yet available.";
    let reply = format!("{first}{again}");
    assert_eq!(said_twice(&reply), None, "the sentence may still go on");
    let reply = format!("{reply} \n");
    let at = said_twice(&reply).expect("a repeat");
    assert_eq!(&reply[..at], format!("{first}The app runs on Macs."));
    // short lines, versions and links are not sentences said twice
    for ok in [
        "On macOS:\n```\nbrahma join\n```\nOn Linux:\n```\nbrahma join\n```\n",
        "See https://mybrahma.com/download for macOS 14.0 and https://mybrahma.com/download for Windows.\n",
        "",
    ] {
        assert_eq!(said_twice(ok), None, "{ok}");
    }
}

/// The chat's own note says who the model is and who made it (chatapi/context.rs); the facts are
/// about Brahma, and only a question that names it gets them.
#[test]
fn who_the_model_is_is_not_about_brahma() {
    for q in [
        "who made you?",
        "Who are you?",
        "what model are you?",
        "who is your creator?",
        "Who trained you?",
        "what is your name",
        "what's today's date?",
    ] {
        is_other(&[q]);
        is_other(&["What is Brahma?", q]);
    }
}

#[test]
fn a_screen_that_cannot_take_text_back_never_shows_a_repeat() {
    let first =
        "Brahma is free and open-source, with no cost to use the app. It runs on Macs and PCs.";
    let stream = |reply: &str| {
        let (mut once, mut shown) = (Once::default(), String::new());
        for w in reply.split_inclusive(' ') {
            match once.add(w) {
                Some(t) => shown.push_str(t),
                None => return shown,
            }
        }
        shown + once.rest()
    };
    let again = "Brahma is free and open-source, with no cost to use the app. More";
    assert_eq!(stream(&format!("{first} {again}")).trim_end(), first);
    // one that only starts like an earlier sentence is shown whole
    for ok in [
        format!("{first} Brahma is free and open-source, and it stays so."),
        format!("{first} Brahma is free"),
    ] {
        assert_eq!(stream(&ok), ok);
    }
}
