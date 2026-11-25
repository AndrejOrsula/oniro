//! `ConfigSchema` generates runtime JSON Schema for algorithm config structs.
//!
//! `oniro::config_schemas()` collects these schemas; the Python package builds Pydantic models
//! from them.
//!
//! `json_schema() -> serde_json::Value` maps Rust types (`Option<T>` is nullable), reads defaults
//! from `Default`, and uses field docs as descriptions.
//!
//! - `#[param(range(..))]`, `min`, and `max` set bounds. Half-open ranges use `exclusiveMaximum`;
//!   the last endpoint wins, and unsigned fields default to minimum 0.
//! - `#[param(step = N)]` emits UI-only `x-step`; it does not set `multipleOf`.
//! - `#[param(enumerated)]` uses serde values from a `ConfigSchemaEnum` unit enum;
//!   `#[param(nested)]` recursively emits the sub-config schema and defaults.
//!
//! Generic structs are rejected; config structs must have named fields.

use proc_macro::TokenStream;
use quote::{ToTokens, quote};
use syn::{
    Data, DeriveInput, Expr, Fields, GenericArgument, PathArguments, Type, parse_macro_input,
};

/// Generate `json_schema()` for a named-field config struct.
#[proc_macro_derive(ConfigSchema, attributes(param))]
#[expect(
    clippy::missing_panics_doc,
    reason = "the only `expect` reads the ident of a named field, which syn always provides"
)]
#[expect(
    clippy::too_many_lines,
    reason = "validates derive input and generates field schema code"
)]
#[must_use]
pub fn derive_config_schema(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let ident = &input.ident;
    let ident_str = ident.to_string();

    // The generated `impl #ident` carries no generics, and the body needs a `Self::default()` to
    // read the field defaults from, so a generic config struct would expand to a malformed impl and
    // fail with an opaque "missing generics" error pointed at the derive. Reject it here alongside
    // the tuple-struct / enum guards below rather than shipping that diagnostic; every oniro config
    // section is a plain concrete struct.
    if !input.generics.params.is_empty() || input.generics.where_clause.is_some() {
        return syn::Error::new_spanned(
            &input.generics,
            "ConfigSchema does not support generic structs (type params, lifetimes, where-clauses)",
        )
        .to_compile_error()
        .into();
    }

    let fields = match &input.data {
        Data::Struct(s) => match &s.fields {
            Fields::Named(named) => &named.named,
            _ => {
                return syn::Error::new_spanned(
                    ident,
                    "ConfigSchema requires a struct with named fields",
                )
                .to_compile_error()
                .into();
            }
        },
        _ => {
            return syn::Error::new_spanned(ident, "ConfigSchema can only be derived for structs")
                .to_compile_error()
                .into();
        }
    };

    let mut inserts = Vec::new();
    let mut defaults = Vec::new();
    for field in fields {
        let fident = field.ident.as_ref().expect("named field");
        let fname = fident.to_string();
        let doc = extract_doc(&field.attrs);
        let type_json = json_type(&field.ty);

        let mut min: Option<Expr> = None;
        let mut max: Option<(Expr, bool)> = None;
        let mut step: Option<Expr> = None;
        let mut nested = false;
        let mut enumerated = false;
        for attr in &field.attrs {
            if !attr.path().is_ident("param") {
                continue;
            }
            let res = attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("nested") {
                    nested = true;
                    Ok(())
                } else if meta.path.is_ident("enumerated") {
                    enumerated = true;
                    Ok(())
                } else if meta.path.is_ident("range") {
                    // range(a..=b) or range(a..b)
                    let content;
                    syn::parenthesized!(content in meta.input);
                    let r: syn::ExprRange = content.parse()?;
                    if let Some(s) = r.start {
                        min = Some(*s);
                    }
                    if let Some(e) = r.end {
                        max = Some((*e, matches!(r.limits, syn::RangeLimits::HalfOpen(_))));
                    }
                    Ok(())
                } else if meta.path.is_ident("min") {
                    min = Some(meta.value()?.parse()?);
                    Ok(())
                } else if meta.path.is_ident("max") {
                    max = Some((meta.value()?.parse()?, false));
                    Ok(())
                } else if meta.path.is_ident("step") {
                    step = Some(meta.value()?.parse()?);
                    Ok(())
                } else {
                    Err(meta.error(
                        "unknown #[param(...)] key (expected nested/enumerated/range/min/max/step)",
                    ))
                }
            });
            if let Err(e) = res {
                return e.to_compile_error().into();
            }
        }

        if nested {
            // A sub-config field: its property IS the sub-struct's own json_schema() (recursion),
            // decorated with this field's doc and, like a leaf, this struct's default value of the
            // field. The field type must also `#[derive(ConfigSchema)]`.
            let fty = &field.ty;
            defaults.push(quote! {
                __values.insert(#fname.to_string(), __d.#fident.json_schema_defaults());
            });
            inserts.push(quote! {
                {
                    let mut __nested = <#fty>::json_schema();
                    if let ::serde_json::Value::Object(ref mut __m) = __nested {
                        __m.insert("default".to_string(), __defaults[#fname].clone());
                        __m.insert("description".to_string(), ::serde_json::Value::String(#doc.to_string()));
                    }
                    __props.insert(#fname.to_string(), __nested);
                }
            });
            continue;
        }

        if min.is_none() && is_unsigned(&field.ty) {
            min = Some(syn::parse_quote!(0));
        }
        let min_insert =
            min.map(|m| quote! { __f.insert("minimum".to_string(), ::serde_json::json!(#m)); });
        let max_insert = max.map(|(m, exclusive)| {
            let key = if exclusive {
                "exclusiveMaximum"
            } else {
                "maximum"
            };
            quote! { __f.insert(#key.to_string(), ::serde_json::json!(#m)); }
        });
        let step_insert =
            step.map(|s| quote! { __f.insert("x-step".to_string(), ::serde_json::json!(#s)); });
        let enum_insert = enumerated.then(|| {
            if let Some(enum_ty) = option_inner(&field.ty) {
                quote! {
                    let mut __values = <#enum_ty>::json_schema_values();
                    if let ::serde_json::Value::Array(ref mut __items) = __values {
                        __items.push(::serde_json::Value::Null);
                    }
                    __f.insert("enum".to_string(), __values);
                }
            } else {
                let enum_ty = &field.ty;
                quote! {
                    __f.insert("enum".to_string(), <#enum_ty>::json_schema_values());
                }
            }
        });
        let default_expr = default_value_expr(&field.ty, fident);
        defaults.push(quote! {
            __values.insert(#fname.to_string(), #default_expr);
        });

        inserts.push(quote! {
            {
                let mut __f = ::serde_json::Map::<::std::string::String, ::serde_json::Value>::new();
                __f.insert("type".to_string(), #type_json);
                __f.insert("default".to_string(), __defaults[#fname].clone());
                __f.insert("description".to_string(), ::serde_json::Value::String(#doc.to_string()));
                #min_insert
                #max_insert
                #step_insert
                #enum_insert
                __props.insert(#fname.to_string(), ::serde_json::Value::Object(__f));
            }
        });
    }

    let expanded = quote! {
        impl #ident {
            /// JSON Schema (draft 2020-12) for this config's tunable fields.
            #[must_use]
            pub fn json_schema() -> ::serde_json::Value {
                let __defaults =
                    <#ident as ::core::default::Default>::default().json_schema_defaults();
                let mut __props = ::serde_json::Map::<::std::string::String, ::serde_json::Value>::new();
                #( #inserts )*
                ::serde_json::json!({
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "title": #ident_str,
                    "additionalProperties": false,
                    "properties": ::serde_json::Value::Object(__props),
                })
            }

            /// This value's fields as the JSON object its schema's `default`s are read from:
            /// leaves as their `default` values, nested sections as such objects in turn.
            #[must_use]
            pub(crate) fn json_schema_defaults(&self) -> ::serde_json::Value {
                let __d = self;
                let mut __values =
                    ::serde_json::Map::<::std::string::String, ::serde_json::Value>::new();
                #( #defaults )*
                ::serde_json::Value::Object(__values)
            }
        }
    };
    expanded.into()
}

/// Use unit enum variants as serialized Serde values for fields marked `#[param(enumerated)]`,
/// honoring Serde renames.
#[proc_macro_derive(ConfigSchemaEnum)]
#[must_use]
pub fn derive_config_schema_enum(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    let ident = &input.ident;
    if !input.generics.params.is_empty() || input.generics.where_clause.is_some() {
        return syn::Error::new_spanned(
            &input.generics,
            "ConfigSchemaEnum does not support generic enums",
        )
        .to_compile_error()
        .into();
    }
    let variants = match &input.data {
        Data::Enum(data) => {
            let mut variants = Vec::with_capacity(data.variants.len());
            for variant in &data.variants {
                if !matches!(&variant.fields, Fields::Unit) {
                    return syn::Error::new_spanned(
                        variant,
                        "ConfigSchemaEnum requires unit variants",
                    )
                    .to_compile_error()
                    .into();
                }
                variants.push(&variant.ident);
            }
            variants
        }
        _ => {
            return syn::Error::new_spanned(
                ident,
                "ConfigSchemaEnum can only be derived for enums",
            )
            .to_compile_error()
            .into();
        }
    };

    quote! {
        impl #ident {
            #[must_use]
            pub(crate) fn json_schema_values() -> ::serde_json::Value {
                ::serde_json::Value::Array(::std::vec![
                    #(
                        ::serde_json::to_value(#ident::#variants)
                            .unwrap_or(::serde_json::Value::Null)
                    ),*
                ])
            }
        }
    }
    .into()
}

/// A token stream that evaluates (at runtime, given a `__d: &Self` in scope) to the field's
/// default as a `serde_json::Value`. `f32` / `Option<f32>` go through Rust's shortest-roundtrip
/// `Display` (`format!("{}", 0.2f32)` == `"0.2"`) rather than `serde_json::to_value`, which widens
/// `0.2f32` to the noisy `0.20000000298…`. All other types use `to_value` (already clean).
#[must_use]
fn default_value_expr(ty: &Type, fident: &syn::Ident) -> impl ToTokens {
    let clean_f32 = || {
        quote! {
            ::std::format!("{}", __v).parse::<f64>().ok()
                .and_then(::serde_json::Number::from_f64)
                .map(::serde_json::Value::Number)
                .unwrap_or(::serde_json::Value::Null)
        }
    };
    match f32_kind(ty) {
        F32Kind::Plain => {
            let body = clean_f32();
            quote! { { let __v: f32 = __d.#fident; #body } }
        }
        F32Kind::Optional => {
            let body = clean_f32();
            quote! {
                match __d.#fident {
                    ::core::option::Option::Some(__v) => { #body },
                    ::core::option::Option::None => ::serde_json::Value::Null,
                }
            }
        }
        F32Kind::No => {
            quote! { ::serde_json::to_value(&__d.#fident).unwrap_or(::serde_json::Value::Null) }
        }
    }
}

/// Whether a field type is `f32`, `Option<f32>`, or neither (for clean-default emission).
enum F32Kind {
    Plain,
    Optional,
    No,
}

#[must_use]
fn f32_kind(ty: &Type) -> F32Kind {
    if let Some(inner) = option_inner(ty) {
        return if is_f32_ident(inner) {
            F32Kind::Optional
        } else {
            F32Kind::No
        };
    }
    if is_f32_ident(ty) {
        F32Kind::Plain
    } else {
        F32Kind::No
    }
}

/// Whether `ty` (or the `T` of an `Option<T>`) is an unsigned integer primitive.
#[must_use]
fn is_unsigned(ty: &Type) -> bool {
    let ty = option_inner(ty).unwrap_or(ty);
    matches!(ty, Type::Path(tp) if tp.path.segments.last().is_some_and(|s| {
        ["usize", "u8", "u16", "u32", "u64", "u128"]
            .iter()
            .any(|ty| s.ident == *ty)
    }))
}

#[must_use]
fn is_f32_ident(ty: &Type) -> bool {
    matches!(ty, Type::Path(tp) if tp.path.segments.last().is_some_and(|s| s.ident == "f32"))
}

/// A `serde_json::Value` token stream for a field's JSON Schema `"type"`: a plain string
/// (`"integer"`) or a `["<t>", "null"]` array for `Option<T>`.
#[must_use]
fn json_type(ty: &Type) -> impl ToTokens {
    let JsonSchemaType {
        name: base,
        nullable,
    } = base_json_type(ty);
    if nullable {
        quote! { ::serde_json::json!([#base, "null"]) }
    } else {
        quote! { ::serde_json::json!(#base) }
    }
}

/// JSON Schema type information for a Rust field.
struct JsonSchemaType {
    /// JSON Schema type name of the underlying value.
    name: &'static str,
    /// Whether the schema also admits `null`.
    nullable: bool,
}

/// Resolve the JSON Schema type, unwrapping `Option<T>` to a nullable `T`.
#[must_use]
fn base_json_type(ty: &Type) -> JsonSchemaType {
    if let Some(inner) = option_inner(ty) {
        return JsonSchemaType {
            nullable: true,
            ..base_json_type(inner)
        };
    }
    if let Type::Path(tp) = ty
        && let Some(seg) = tp.path.segments.last()
    {
        let name = seg.ident.to_string();
        let name = match name.as_str() {
            "usize" | "u8" | "u16" | "u32" | "u64" | "u128" | "isize" | "i8" | "i16" | "i32"
            | "i64" | "i128" => "integer",
            "f32" | "f64" => "number",
            "bool" => "boolean",
            // Strings, enums, and newtypes serialize as strings under serde by default.
            _ => "string",
        };
        return JsonSchemaType {
            name,
            nullable: false,
        };
    }
    JsonSchemaType {
        name: "string",
        nullable: false,
    }
}

/// If `ty` is `Option<T>`, return `T`.
#[must_use]
fn option_inner(ty: &Type) -> Option<&Type> {
    if let Type::Path(tp) = ty
        && let Some(seg) = tp.path.segments.last()
        && seg.ident == "Option"
        && let PathArguments::AngleBracketed(a) = &seg.arguments
        && let Some(GenericArgument::Type(t)) = a.args.first()
    {
        return Some(t);
    }
    None
}

/// Concatenate a field's `///` doc-comment lines into one trimmed string.
#[must_use]
fn extract_doc(attrs: &[syn::Attribute]) -> String {
    let mut lines = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("doc") {
            continue;
        }
        if let syn::Meta::NameValue(mnv) = &attr.meta
            && let Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(s),
                ..
            }) = &mnv.value
        {
            lines.push(s.value().trim().to_string());
        }
    }
    lines.join(" ").trim().to_string()
}
